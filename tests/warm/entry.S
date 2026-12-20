/* SPDX-License-Identifier: MIT
 * Rebuild the test guest's own mappings and stack on every entry. For the full role entry,
 * pass the workspace head.S and linker script to run.py.
 */
.section .startup,"ax"
.global startup_64
startup_64:
    lea startup_64(%rip), %rdx
    lea role_pml4(%rip), %rax
    lea role_puds(%rip), %rcx
    or $3, %rcx
    mov %rcx, (%rax)
    mov %rcx, 273*8(%rax)
    lea role_puds(%rip), %rcx
    mov $0x83, %r8
    mov $512, %r9
2:  mov %r8, (%rcx)
    add $0x40000000, %r8
    add $8, %rcx
    dec %r9
    jnz 2b
    lea upper(%rip), %rcx
    or $3, %rcx
    mov %rcx, 511*8(%rax)
    lea kernel(%rip), %rcx
    or $3, %rcx
    mov %rcx, upper+510*8(%rip)
    mov %rdx, %r8
    or $0x83, %r8
    lea kernel+16*8(%rip), %rcx
    mov $16, %r9
1:  mov %r8, (%rcx)
    add $0x200000, %r8
    add $8, %rcx
    dec %r9
    jnz 1b
    mov %rdx, %r8
    sub $0x2000000, %r8
    mov %r8, role_phys_delta(%rip)
    mov %rax, %cr3
    movabs $high, %rax
    jmp *%rax
high:
    movabs $stack_top, %rsp
    movq $0, role_pml4(%rip)
    mov %cr3, %rax
    mov %rax, %cr3
    mov %rsi, %rdi
    call start_kernel
    ud2
.bss
.align 4096
.global role_pml4, role_phys_delta
role_pml4: .skip 4096
.global role_puds
role_puds: .skip 524288
upper: .skip 4096
kernel: .skip 4096
role_phys_delta: .skip 16
.skip 0x200000
stack_top:
