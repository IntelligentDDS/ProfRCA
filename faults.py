from enum import Enum

class FaultType(Enum):
    EPOLL_WAIT_DELAY = (1, "./data_fault/5m/strace_epoll_wait/{}/", "Epoll wait related system calls delay", "epoll_wait", "__x64_sys_epoll_pwait")
    FUTEX_DELAY = (2, "./data_fault/5m/strace_futex/{}/", "Futex related system calls delay", "futex", "__x64_sys_futex")
    READ_DELAY = (3, "./data_fault/5m/strace_read/{}/", "Read related system calls delay", "read", "__x64_sys_read")
    WRITE_DELAY = (4, "./data_fault/5m/strace_write/{}/", "Write related system calls delay", "write", "__x64_sys_write")

    def __init__(self, code, path, description, function_name, syscall_function_name):
        self.code = code
        self.path = path
        self.description = description
        self.function_name = function_name
        self.syscall_function_name = syscall_function_name

    def __str__(self):
        return f"{self.name}: {self.path}, {self.description}, {self.function_name}, {self.syscall_function_name}"
    
    def __repr__(self):
        return f"{self.name} ({self.code}): {self.path}, {self.description}, {self.function_name}, {self.syscall_function_name}"
    
    def __eq__(self, other):
        return self.code == other.code
            
