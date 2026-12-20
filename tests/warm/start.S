/* SPDX-License-Identifier: MIT
 * QEMU multiboot shim. QEMU loads the cold ELF at its physical addresses.
 * Reserve the first 64 MiB for the cold image, boot page and firmware.
 */
.section .text
.code32
.long 0x1badb002, 3, -(0x1badb002 + 3)
.globl _start
_start:
    cli
    cld
    mov $0x9000, %edi
    xor %eax, %eax
    mov $4096, %ecx
    rep stosl
    movb $1, 0x91e8
    movl $0x4000000, 0x92d0
    movl $0x8000000, 0x92d8
    movl $1, 0x92e0
    movl $0xb003, 0xa000
    movl $0x83, 0xb000
    mov $0xa000, %eax
    mov %eax, %cr3
    mov %cr4, %eax
    or $0x620, %eax
    mov %eax, %cr4
    mov $0xc0000080, %ecx
    rdmsr
    or $0x100, %eax
    wrmsr
    lgdt gdt_ptr
    mov $0x9000, %esi
    mov %cr0, %eax
    and $-5, %eax
    or $0x80000003, %eax
    mov %eax, %cr0
    ljmp $8, $ENTRY_PA
gdt:
    .quad 0, 0x00af9a000000ffff, 0x00cf92000000ffff
gdt_ptr:
    .word 23
    .long gdt
