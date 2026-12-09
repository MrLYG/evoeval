"""harbor-parity: run a command confined to a few folders (Linux Landlock).

In the Harbor sandbox the agent sees only its own container. On this machine the
agent would see every file its user can read. Landlock (Linux >= 5.13, no root
needed) restricts the process and all its children: full access below the --rw
folders, read and execute access below the --ro folders, nothing elsewhere. With
--tcp-connect PORT (Landlock ABI 4, Linux >= 6.7), TCP connections are allowed only
to these ports.

usage: python landlock_exec.py --rw DIR ... --ro DIR ... [--tcp-connect PORT] -- CMD ARGS...
"""
import argparse
import ctypes
import os
import sys

SYS_CREATE_RULESET = 444
SYS_ADD_RULE = 445
SYS_RESTRICT_SELF = 446
PR_SET_NO_NEW_PRIVS = 38
RULE_PATH_BENEATH = 1
RULE_NET_PORT = 2
NET_CONNECT_TCP = 1 << 1
CREATE_RULESET_VERSION = 1

EXECUTE = 1 << 0
WRITE_FILE = 1 << 1
READ_FILE = 1 << 2
READ_DIR = 1 << 3
# ABI 1: rights 0..12; ABI 2 adds REFER (13); ABI 3 adds TRUNCATE (14).
ABI_FS_BITS = {1: 13, 2: 14, 3: 15}


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class NetPortAttr(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


class PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def restrict(rw, ro, tcp_ports):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(SYS_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(CREATE_RULESET_VERSION))
    if abi < 1:
        raise OSError(ctypes.get_errno(), "Landlock is not available")
    all_fs = (1 << ABI_FS_BITS.get(abi, 15)) - 1
    if tcp_ports and abi < 4:
        raise OSError(0, f"Landlock ABI {abi} cannot restrict TCP connections (needs 4)")
    attr = RulesetAttr(all_fs, NET_CONNECT_TCP if tcp_ports else 0)
    size = ctypes.sizeof(attr) if abi >= 4 else 8
    fd = libc.syscall(SYS_CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
    read_exec = EXECUTE | READ_FILE | READ_DIR
    for paths, access in ((rw, all_fs), (ro, read_exec)):
        for path in paths:
            if not os.path.exists(path):
                continue
            path_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            allowed = access if os.path.isdir(path) else access & (EXECUTE | WRITE_FILE | READ_FILE | (1 << 14))
            rule = PathBeneathAttr(allowed, path_fd)
            if libc.syscall(SYS_ADD_RULE, ctypes.c_int(fd), ctypes.c_int(RULE_PATH_BENEATH), ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
                raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {path}")
            os.close(path_fd)
    for port in tcp_ports:
        rule = NetPortAttr(NET_CONNECT_TCP, port)
        if libc.syscall(SYS_ADD_RULE, ctypes.c_int(fd), ctypes.c_int(RULE_NET_PORT), ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
            raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for port {port}")
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
    if libc.syscall(SYS_RESTRICT_SELF, ctypes.c_int(fd), ctypes.c_uint32(0)) < 0:
        raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rw", action="append", default=[])
    parser.add_argument("--ro", action="append", default=[])
    parser.add_argument("--tcp-connect", action="append", type=int, default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command")
    restrict(args.rw, args.ro, args.tcp_connect)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
