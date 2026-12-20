/* SPDX-License-Identifier: MIT */
ENTRY(startup_64)
PHDRS { code PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); }
K = 0xffffffff80000000;
SECTIONS {
    . = K + 0x2000000;
    _text = .;
    .text : AT(ADDR(.text)-K) { *(.startup .head.text) *(.text .text.*) } :code
    .rodata : AT(ADDR(.rodata)-K) { *(.rodata .rodata.*) } :code
    . = ALIGN(4096);
    .data : AT(ADDR(.data)-K) { *(.data .data.* .got .got.*) } :data
    __bss_start = .;
    .bss : AT(ADDR(.bss)-K) { *(.bss .bss.* COMMON) } :data
    _end = .;
    ASSERT(_end < K + 0x4000000, "CPU guest exceeds cold reservation")
    /DISCARD/ : { *(.eh_frame* .comment .note*) }
}
