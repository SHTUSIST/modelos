/* SPDX-License-Identifier: MIT
 * Adapt the role start_kernel ABI to the test guest. Use the load delta
 * calculated by the entry code for the actual physical image bounds.
 */
.text
.global start_kernel
start_kernel:
    lea _text(%rip), %rsi
    lea _end(%rip), %rdx
    mov $0x80000000, %eax
    add role_phys_delta(%rip), %rax
    add %rax, %rsi
    add %rax, %rdx
    /* A stale text mapping returns the predecessor's generation. */
    movabs $0x475452414e530000, %rcx
    movzwl %cx, %ecx
    jmp warm_test
