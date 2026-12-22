"""Stage or monitor the CPU-only S9 campaign using the existing verified TACC transport."""

from argparse import ArgumentParser
import ast
from gzip import GzipFile
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
import re
import shlex
from tarfile import TarInfo, open as tar_open

ROOT = Path(__file__).resolve().parents[1]
PINNED_RESULTS = ("results/s5/reproduction/sakshi_s5.py", "results/s5/reproduction/run.json")


def bundle(path, roots=("sakshi_s9", "s9_results"), slurm_names=("s9_campaign.slurm", "s9_profile.slurm")):
    src = list((ROOT/"src/sakshi").rglob("*.py"))
    available = {p.stem: p for p in (ROOT/"scripts").glob("*.py")}
    script_names = set(roots)
    remaining = list(script_names)
    while remaining:
        source = available[remaining.pop()]
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8-sig"))):
            imports = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in imports:
                top = name.split(".")[0]
                if top in available and top not in script_names:
                    script_names.add(top)
                    remaining.append(top)
    scripts = [available[name] for name in script_names]
    files = src + scripts + [ROOT/file for file in PINNED_RESULTS]
    work = ROOT/"scripts/slurm"
    files += [work/name for name in slurm_names]
    with path.open("wb") as raw, GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed, tar_open(
            fileobj=compressed, mode="w") as archive:
        for file in sorted(files):
            data = file.read_bytes()
            if file.suffix == ".slurm":
                data = data.replace(b"\r\n", b"\n")
            info = TarInfo("Sakshi/"+file.relative_to(ROOT).as_posix())
            info.size = len(data)
            info.mode = 0o644
            archive.addfile(info, BytesIO(data))
    return sha256(path.read_bytes()).hexdigest()


def output(transport, command):
    with transport.open_session() as channel:
        channel.set_combine_stderr(True)
        channel.exec_command(command)
        data = channel.makefile("rb").read().decode(errors="replace")
        status = channel.recv_exit_status()
    if status:
        raise RuntimeError(f"Remote command exited {status}: {data.strip()}")
    return data.strip()


def helper(path):
    spec = spec_from_file_location("tacc_transport", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    return module


def stage(transport, path, digest, project, python_module, python):
    directory = "s9-"+digest[:12]
    quoted = shlex.quote(directory)
    root = output(transport, f'cd "$SCRATCH"; umask 077; mkdir -p -- "sakshi/{quoted}/logs"; realpath -- "sakshi/{quoted}"')
    with transport.open_sftp_client() as sftp:
        sftp.put(str(path), root+"/source.tar.gz")
    qroot = shlex.quote(root)
    account = f"-A {shlex.quote(project)}" if project else ""
    environment = ["ALL"]
    if python_module:
        if not re.fullmatch(r"[A-Za-z0-9_.+/-]+", python_module):
            raise ValueError("Malformed TACC module name")
        environment.append(f"S9_PYTHON_MODULE={python_module}")
    if python:
        if not re.fullmatch(r"/[A-Za-z0-9_.+/-]+", python):
            raise ValueError("Pass an absolute remote Python executable")
        environment.append(f"S9_PYTHON={python}")
    exported = "--export="+shlex.quote(",".join(environment))
    script = f'''
set -euo pipefail
cd {qroot}
exec 9>submit.lock
flock 9
printf '%s  source.tar.gz\n' {shlex.quote(digest)} | sha256sum -c -
tar -xzf source.tar.gz
job_pattern='[0-9]+(;[A-Za-z0-9_.-]+)?'
if ! grep -qEx "$job_pattern" profile.job 2>/dev/null; then
  sbatch --parsable {account} {exported} -o logs/profile-%j.log Sakshi/scripts/slurm/s9_profile.slurm "$PWD" > profile.wrapper.log
  grep -Ex "$job_pattern" profile.wrapper.log > profile.job
fi
profile=$(grep -Ex "$job_pattern" profile.job | cut -d';' -f1)
if ! grep -qEx "$job_pattern" development.job 2>/dev/null; then
  sbatch --parsable {account} --array=0-11%4 --kill-on-invalid-dep=yes --dependency=afterok:"$profile" -o logs/seed-%A_%a.log Sakshi/scripts/slurm/s9_campaign.slurm "$PWD" > development.wrapper.log
  grep -Ex "$job_pattern" development.wrapper.log > development.job
fi
printf '%s\n' "$PWD"
printf 'profile '; cat profile.job
printf 'development '; cat development.job
'''
    return output(transport, "bash -lc "+shlex.quote(script))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("bundle", "preflight", "submit", "status"))
    p.add_argument("--transport", type=Path)
    p.add_argument("--username", default="sujato_ts")
    p.add_argument("--bundle", type=Path, default=ROOT/"results/s9/s9_tacc_source.tar.gz")
    p.add_argument("--project")
    p.add_argument("--python-module")
    p.add_argument("--python")
    p.add_argument("--remote")
    args = p.parse_args()
    if args.action == "bundle":
        args.bundle.parent.mkdir(parents=True, exist_ok=True)
        print(bundle(args.bundle))
        return
    if not args.transport:
        p.error("Pass the existing TACC transport script with --transport.")
    module = helper(args.transport)
    try:
        with module.connect(args.username) as connection:
            if args.action == "preflight":
                cmd = 'hostname; sinfo -p vm-small -o "%P %a %l %D"; qlimits; /usr/local/etc/taccinfo; squeue -u "$USER"; module -t avail python3 2>&1'
                code = module.run(connection, cmd)
                if code:
                    raise SystemExit(code)
            elif args.action == "submit":
                digest = sha256(args.bundle.read_bytes()).hexdigest()
                print(stage(connection, args.bundle, digest, args.project, args.python_module, args.python), flush=True)
            else:
                if not args.remote:
                    p.error("Pass --remote for status.")
                root = shlex.quote(args.remote)
                cmd = f'cd {root} && ids=$(cut -d";" -f1 profile.job development.job | paste -sd, -) && sacct -j "$ids" -o JobID,State,Elapsed,AllocCPUS,TotalCPU,ExitCode'
                print(output(connection, cmd))
    except module.paramiko.AuthenticationException:
        raise SystemExit("TACC rejected the authentication response from the local .env.") from None


if __name__ == "__main__":
    main()
