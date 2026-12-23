"""Pack the NInfer-all release so that it runs on Kaggle's older glibc (free CPU notebook).

Writes eng.tar.zst, which must be unpacked to /tmp because the interpreter path is fixed.
"""

import os

print(os.environ.get("KAGGLE_CONTAINER_NAME"), flush=True)

import glob
import lzma
import subprocess
import urllib.request

OUT = "/kaggle/working"
ENGINE = "/tmp/eng"
DEBIAN = f"{ENGINE}/deb13"
RELEASE = "https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-23.1"
NAME = "ninfer-linux-x64-cuda12.9-13.4-5886daa488ae"
PACKAGES = {"libc6", "libstdc++6", "libgcc-s1", "zlib1g"}


def shell(command):
    print("$", command[:300], flush=True)
    done = subprocess.run(command, shell=True, text=True, capture_output=True, timeout=1500)
    print((done.stdout + done.stderr)[-5000:], "rc", done.returncode, flush=True)
    return done.stdout


os.makedirs(DEBIAN)
shell("(apt-get update -qq; apt-get install -y -qq zstd patchelf) 2>&1 | tail -3")
shell(f"cd /tmp && curl -sSLO {RELEASE}/{NAME}.tar.zst.001 && curl -sSLO {RELEASE}/SHA256SUMS-{NAME}.txt"
      f" && sha256sum -c SHA256SUMS-{NAME}.txt && zstd -dc {NAME}.tar.zst.001 | tar x -C {ENGINE}"
      f" && mv {ENGINE}/{NAME} {ENGINE}/ninfer; ls -la {ENGINE}/ninfer")

index = "https://deb.debian.org/debian/dists/trixie/main/binary-amd64/Packages.xz"
for stanza in lzma.decompress(urllib.request.urlopen(index).read()).decode().split("\n\n"):
    fields = dict(line.split(": ", 1) for line in stanza.split("\n") if ": " in line and line[0] != " ")
    if fields.get("Package") in PACKAGES:
        shell(f"cd /tmp && curl -sSLo p.deb https://deb.debian.org/debian/{fields['Filename']}"
              f" && echo '{fields['SHA256']}  p.deb' | sha256sum -c && dpkg-deb -x p.deb {DEBIAN}")

interpreter = shell(f"find {DEBIAN} -name ld-linux-x86-64.so.2 -not -type l").split()[0]
libraries = f"{DEBIAN}/usr/lib/x86_64-linux-gnu"
for path in sorted(glob.glob(f"{ENGINE}/ninfer/ninfer*")):
    with open(path, "rb") as handle:
        is_program = handle.read(4) == b"\x7fELF"
    if is_program:
        shell(f"patchelf --set-interpreter {interpreter} '{path}'")
shell(f"LD_LIBRARY_PATH={libraries} {ENGINE}/ninfer/ninfer-serve --version")
shell(f"tar -C /tmp -cf - eng | zstd -T4 -3 -o {OUT}/eng.tar.zst; ls -la {OUT}")
