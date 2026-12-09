"""Find which DLL dependency of a Windows DLL is missing.
Usage:  python check_dlls.py "C:\\Program Files\\PostgreSQL\\18\\lib\\postgis-3.dll"
It follows the dependencies of the DLL (and of the DLLs it finds) and prints anything it cannot locate."""
import os, sys
import pefile

target = os.path.abspath(sys.argv[1])
pg_bin = os.environ.get("PG_BIN", r"C:\Program Files\PostgreSQL\18\bin")
windir = os.environ.get("WINDIR", r"C:\Windows")
sysdirs = [os.path.join(windir, "System32"), windir]
extra = [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
search = [os.path.dirname(target), pg_bin] + sysdirs + extra


def locate(name):
    for d in search:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def imports(path):
    pe = pefile.PE(path, fast_load=True)
    pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
    return [e.dll.decode().lower() for e in getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])]


seen, missing = set(), []


def walk(path):
    for dep in imports(path):
        if dep in seen or dep.startswith(("api-ms-win-", "ext-ms-win-")):
            continue
        seen.add(dep)
        found = locate(dep)
        if found is None:
            missing.append((dep, os.path.basename(path)))
            continue
        if not found.lower().startswith(tuple(s.lower() for s in sysdirs)):
            walk(found)


walk(target)
print("Checked", len(seen), "dependencies of", os.path.basename(target))
if missing:
    print("\nMISSING (dependency, needed by):")
    for dep, by in missing:
        print("  ", dep, "<- needed by", by)
else:
    print("\nNo missing dependencies found by name. The problem may be a wrong-version library (see the file dates).")