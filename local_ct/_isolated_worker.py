"""Linux x86_64 one-shot child. Never import user files before lockdown."""
import ctypes as c
import errno
import json
import os
import resource
import sys
import tempfile

START = b"CT_ISOLATED_V1\n"
libc = c.CDLL(None, use_errno=True)
libc.syscall.restype = c.c_long


def must(rc, operation):
    if rc < 0:
        err = c.get_errno()
        raise OSError(err, f"{operation}: {os.strerror(err)}")
    return rc


class Rules(c.Structure):
    _fields_ = [("handled_access_fs", c.c_uint64), ("handled_access_net", c.c_uint64)]


class Beneath(c.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", c.c_uint64), ("parent_fd", c.c_int32)]


def landlock(purelib, scratch):
    # Linux x86_64 syscall numbers. Handle all ABI 4 file rights, TCP bind/connect.
    create, add, restrict = 444, 445, 446
    abi = must(libc.syscall(create, None, 0, 1), "Landlock ABI probe")
    if abi < 4:
        raise RuntimeError("Landlock ABI >= 4 required")
    rules = Rules((1 << 15) - 1, 3)
    ruleset = must(libc.syscall(create, c.byref(rules), c.sizeof(rules), 0), "Landlock ruleset")
    read = (1 << 2) | (1 << 3)
    # Write, remove, make directory, make regular file, truncate. No links, devices, or sockets.
    rw = read | sum(1 << bit for bit in (1, 4, 5, 7, 8, 14))
    try:
        for path, rights in (("/usr/lib", read), (purelib, read), (scratch, rw)):
            fd = os.open(path, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                rule = Beneath(rights, fd)
                must(libc.syscall(add, ruleset, 1, c.byref(rule), 0), "Landlock path")
            finally:
                os.close(fd)
        must(libc.syscall(restrict, ruleset, 0), "Landlock restrict")
    finally:
        os.close(ruleset)


def seccomp(lib):
    ptr, u32, i32 = c.c_void_p, c.c_uint32, c.c_int
    lib.seccomp_init.argtypes = [u32]
    lib.seccomp_init.restype = ptr
    lib.seccomp_release.argtypes = [ptr]
    lib.seccomp_release.restype = None
    lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [ptr, u32, i32, u32, ptr]
    lib.seccomp_load.argtypes = [ptr]
    allow, deny = 0x7fff0000, 0x00050000 | errno.EPERM
    ctx = lib.seccomp_init(deny)
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    # No process creation, exec, interprocess signals, networking, ptrace, io_uring,
    # descriptor passing, mounts, ioctl, chmod, symlinks, hard links or privilege changes.
    permitted = """
        read write readv writev pread64 close lseek fstat stat lstat newfstatat statx
        open openat getdents64 readlink readlinkat access faccessat getcwd chdir
        mkdir mkdirat unlink unlinkat rmdir
        brk mmap mremap mprotect munmap madvise
        rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack
        clock_gettime clock_getres clock_nanosleep gettimeofday nanosleep time
        getpid gettid getuid geteuid getgid getegid getrandom uname getrusage
        futex sched_yield exit exit_group
    """.split()
    try:
        for name in permitted:
            nr = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if nr < 0 or lib.seccomp_rule_add_array(ctx, allow, nr, 0, None) != 0:
                raise RuntimeError(f"Cannot install seccomp rule for {name}")
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError("seccomp_load failed")
    finally:
        lib.seccomp_release(ctx)


def lockdown(purelib):
    if sys.platform != "linux" or os.uname().machine != "x86_64" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Requires Linux x86_64 and CPython 3.12")
    if 0 in os.getresuid() or os.getresuid() != (os.getuid(),) * 3:
        raise RuntimeError("Use a non-root account without setuid")
    with open("/proc/self/status") as f:
        status = dict(s.strip().split(":", 1) for s in f if ":" in s)
    if any(int(status[k], 16) for k in ("CapInh", "CapPrm", "CapEff", "CapAmb")):
        raise RuntimeError("Worker has Linux capabilities")
    if int(status["Threads"]) != 1:
        raise RuntimeError("Worker must be single-threaded")
    must(libc.prctl(38, 1, 0, 0, 0), "PR_SET_NO_NEW_PRIVS")
    must(libc.prctl(4, 0, 0, 0, 0), "PR_SET_DUMPABLE")
    scratch = os.getcwd()
    if not scratch.startswith("/tmp/ct-eval-") or os.stat(scratch).st_mode & 0o077:
        raise RuntimeError("A private scratch directory is required")
    if not purelib.endswith("/lib/python3.12/site-packages") or purelib != os.path.realpath(purelib):
        raise RuntimeError("Expected a resolved Python 3.12 virtualenv site-packages directory")
    os.umask(0o077)
    tempfile.tempdir = scratch
    for kind, size in (
        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NPROC, 0), (resource.RLIMIT_FSIZE, 65536),
        (resource.RLIMIT_CPU, 8), (resource.RLIMIT_AS, 2 << 30), (resource.RLIMIT_NOFILE, 48),
        (resource.RLIMIT_MEMLOCK, 0), (resource.RLIMIT_STACK, 8 << 20),
    ):
        _, hard = resource.getrlimit(kind)
        cap = min(hard, size) if hard != resource.RLIM_INFINITY else size
        resource.setrlimit(kind, (cap, cap))
        if resource.getrlimit(kind) != (cap, cap):
            raise RuntimeError(f"Failed to enforce resource limit {kind}")
    # Load the trusted library before denying /etc/ld.so.cache.
    seccomp_lib = c.CDLL("libseccomp.so.2")
    landlock(purelib, scratch)
    seccomp(seccomp_lib)
    # Prove the filters are active before accepting any input.
    c.set_errno(0)
    if libc.syscall(110) != -1 or c.get_errno() != errno.EPERM:  # getppid
        raise RuntimeError("Seccomp denial probe failed")
    try:
        with open("/usr/bin/python3", "rb"):
            raise RuntimeError("Landlock denial probe failed")
    except PermissionError as err:
        if err.errno != errno.EACCES:
            raise
    sys.path.append(purelib)


def main():
    lockdown(sys.argv[1])
    sys.argv[:] = ["isolated", "submission"]
    os.write(1, START)
    payload = json.load(sys.stdin)
    marker = payload.pop("marker")
    ns = {}
    passed = []
    try:
        exec(compile(payload["setup"], "<setup>", "exec"), ns)
        exec(compile(payload["code"], "<code>", "exec"), ns)
    except BaseException:
        compiled = False
    else:
        compiled = True
        for stmt in payload["tests"]:
            try:
                exec(compile(stmt, "<test>", "exec"), ns)
                passed.append(True)
            except BaseException:
                passed.append(False)
    verdict = json.dumps({"compiled": compiled, "results": passed}, separators=(",", ":"))
    os.write(1, ("\n" + marker + verdict + "\n").encode())


if __name__ == "__main__":
    main()
