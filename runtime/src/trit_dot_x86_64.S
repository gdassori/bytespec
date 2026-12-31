/*
 * SysV x86-64 AVX2 + FMA + F16C row kernels. Arguments in order:
 *   rdi = packed row, rsi/rdx = permuted FP64 inputs (rdx unused for single),
 *   rcx = nonzero block count, r8 = T3_2 scale grid.
 * Return two FP64 sums in xmm0/xmm1. The two specializations have exactly
 * the same sum order. Neither reads outside the supplied blocks.
 *
 * ymm0..3  packed digit streams       ymm8..11   partial sums for x0 and x1
 * ymm4..6  codes and scratch          ymm12..13  comparison constants
 * ymm7     saved high trits          ymm14..15  scaled sums across blocks
 */
#if defined(__x86_64__)
    .section .rodata
    .p2align 5
.Lcenter:   .fill 32,1,128
.Lminus42:  .fill 32,1,-42
.Lplus42:   .fill 32,1,42
.Lhigh_order:
    .byte 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    .byte 0,1,2,3,4,5,6,7,8,10,12,14,9,11,13,15

.Lminus25:  .fill 32,1,-25
.Lplus25:   .fill 32,1,25
.Lminus76:  .fill 32,1,-76
.Lplus76:   .fill 32,1,76
.Lbit0:     .fill 32,1,1
.Lpair_low: .fill 16,2,0x0201
.Lpair_high:.fill 16,2,28
.Lp5_even:  .fill 32,1,254
.Linterleave:
    .rept 2
    .byte 0,4,1,5,2,6,3,7,8,12,9,13,10,14,11,15
    .endr
.Lwindows:
    .byte 0,1,0,1,0,1,1,2,1,2,1,2,2,3,2,3
    .byte 3,4,3,4,3,4,4,5,4,5,4,5,5,6,5,6
.Lshift:
    .rept 2
    .short 8192,1024,128,4096,512,64,2048,256
    .endr

    .text

/* Accumulate four integer codes per FMA. Integer times FP32 is exact in
 * FP64, including the largest finite activation. Share conversion across
 * both inputs. T3_3 keeps the first and second 64 weights in separate sums. */
    .macro dot8 src, off, pair, a=8, b=9, c=10, d=11
    vpmovsxbd \src, %ymm5
    vcvtdq2pd %xmm5, %ymm6
    vextracti128 $1, %ymm5, %xmm5
    vfmadd231pd \off(%rsi), %ymm6, %ymm\a
    .if \pair
    vfmadd231pd \off(%rdx), %ymm6, %ymm\c
    .endif
    vcvtdq2pd %xmm5, %ymm5
    vfmadd231pd (\off+32)(%rsi), %ymm5, %ymm\b
    .if \pair
    vfmadd231pd (\off+32)(%rdx), %ymm5, %ymm\d
    .endif
    .endm

    .macro dot_codes off, pair, split, last
    .if \split
    dot8 %xmm4, \off, \pair, 8,8,10,10
    vpsrldq $8, %xmm4, %xmm6
    dot8 %xmm6, (\off+64), \pair, 9,9,11,11
    .else
    dot8 %xmm4, \off, \pair
    vpsrldq $8, %xmm4, %xmm6
    dot8 %xmm6, (\off+64), \pair
    .endif
    vextracti128 $1, %ymm4, %xmm4
    dot8 %xmm4, (\off+128), \pair
    .if \last
    vpsrldq $8, %xmm4, %xmm6
    dot8 %xmm6, (\off+192), \pair
    .endif
    .endm

/* Each stream contains 24 low bytes with five trits each, plus two high
 * bytes with four each. Replicate the two high bytes in the unused tail.
 * Centering by 128 commutes with multiplication by any odd radix mod 256. */
    .macro stream reg, low, tail, high
    vmovdqu \low, %xmm\reg
    vmovq \tail, %xmm5
    vpinsrw $4, \high, %xmm5, %xmm5
    vpshufhw $0, %xmm5, %xmm5
    vinserti128 $1, %xmm5, %ymm\reg, %ymm\reg
    vpxor .Lcenter(%rip), %ymm\reg, %ymm\reg
    .endm

/* A centered byte below -42 gives -1, above 42 gives +1. The next
 * trit is obtained by multiplying by 3 modulo 256. Combine the streams
 * as signed base-three digits, whose largest magnitude is 40 for U81. */
    .macro trit reg, more
    vpcmpgtb %ymm\reg, %ymm12, %ymm5
    vpcmpgtb %ymm13, %ymm\reg, %ymm6
    .if \reg == 0
    vpsubb %ymm6, %ymm5, %ymm4
    .else
    vpsubb %ymm6, %ymm5, %ymm5
    vpaddb %ymm4, %ymm4, %ymm6
    vpaddb %ymm4, %ymm6, %ymm4
    vpaddb %ymm5, %ymm4, %ymm4
    .endif
    .if \more
    vpaddb %ymm\reg, %ymm\reg, %ymm5
    vpaddb %ymm\reg, %ymm5, %ymm\reg
    .endif
    .endm

    .macro ternary parts, pair, split
    .irp digit, 0,1,2,3,4
    trit 0, (\digit < 4)
    .if \parts >= 3
    trit 1, (\digit < 4)
    trit 2, (\digit < 4)
    .endif
    .if \parts == 4
    trit 3, (\digit < 4)
    .endif
    /* Keep one high-byte pair per round. Append all eight to round five. */
    .if \digit == 0
    vmovdqa %ymm4, %ymm7
    .elseif \digit < 4
    vpblendw $(16 << \digit), %ymm4, %ymm7, %ymm7
    .else
    vpshufb .Lhigh_order(%rip), %ymm7, %ymm7
    vpblendd $0xc0, %ymm7, %ymm4, %ymm4
    .endif
    dot_codes (\digit*192), \pair, \split, (\digit == 4)
    .endr
    .endm

/* P5_1 has 32 triples and 16 pairs. Align the six-byte field of
 * three-bit fragments using overlapping little-endian word windows.
 * The final load also covers the in-block scale. Its bits are discarded. */
    .macro pentary pair
    vmovdqu (%rdi), %ymm0
    vpshufb .Linterleave(%rip), %ymm0, %ymm1
    vpand .Lbit0(%rip), %ymm1, %ymm1
    vpmaddubsw .Lpair_low(%rip), %ymm1, %ymm1
    vpbroadcastq 32(%rdi), %ymm2
    vpshufb .Lwindows(%rip), %ymm2, %ymm2
    vpmullw .Lshift(%rip), %ymm2, %ymm2
    vpsrlw $11, %ymm2, %ymm2
    vpand .Lpair_high(%rip), %ymm2, %ymm2
    vpor %ymm2, %ymm1, %ymm1
    vpsllw $3, %ymm1, %ymm1
    vextracti128 $1, %ymm1, %xmm2
    vpackuswb %xmm2, %xmm1, %xmm1
    /* Normalize both kinds of codes to fractions with denominator 256. */
    vpand .Lp5_even(%rip), %ymm0, %ymm0
    vpxor .Lcenter(%rip), %ymm0, %ymm0
    vpxor .Lcenter(%rip), %xmm1, %xmm1
    vpaddb %xmm1, %xmm1, %xmm2
    vpaddb %xmm2, %xmm2, %xmm2
    vpaddb %xmm1, %xmm2, %xmm2
    vinserti128 $1, %xmm2, %ymm1, %ymm1
    .irp digit, 0,1,2,3
    .if \digit == 3
    vmovdqa %ymm1, %ymm0
    .endif
    vpcmpgtb %ymm0, %ymm12, %ymm4
    vpcmpgtb .Lplus25(%rip), %ymm0, %ymm5
    vpsubb %ymm5, %ymm4, %ymm4
    vpcmpgtb %ymm0, %ymm13, %ymm5
    vpcmpgtb .Lplus76(%rip), %ymm0, %ymm6
    vpsubb %ymm6, %ymm5, %ymm5
    vpaddb %ymm5, %ymm4, %ymm4
    .if \digit < 2
    vpaddb %ymm0, %ymm0, %ymm5
    vpaddb %ymm5, %ymm5, %ymm5
    vpaddb %ymm0, %ymm5, %ymm0
    .endif
    dot_codes (\digit*256), \pair, 0, 1
    .endr
    .endm

    .macro reduce src, dst
    vextractf128 $1, %ymm\src, %xmm\dst
    vaddpd %xmm\src, %xmm\dst, %xmm\dst
    vhaddpd %xmm\dst, %xmm\dst, %xmm\dst
    .endm

    .macro kernel name, size, parts, pair, split=0, grid=0
    .p2align 5
    .globl bytespec_\name
    .type bytespec_\name,@function
bytespec_\name:
    vxorpd %ymm14, %ymm14, %ymm14
    vxorpd %ymm15, %ymm15, %ymm15
    .if \parts == 0
    vmovdqa .Lminus25(%rip), %ymm12
    vmovdqa .Lminus76(%rip), %ymm13
    .else
    vmovdqa .Lminus42(%rip), %ymm12
    vmovdqa .Lplus42(%rip), %ymm13
    .endif
    .p2align 4
.Lblock\@:
    .if \grid
    leaq 12(%rdi), %r9
    leaq 4(%rdi), %r11
    xorl %r10d, %r10d
.Lgroup\@:
    .endif
    vxorpd %ymm8, %ymm8, %ymm8
    vxorpd %ymm9, %ymm9, %ymm9
    .if \pair
    vxorpd %ymm10, %ymm10, %ymm10
    vxorpd %ymm11, %ymm11, %ymm11
    .endif
    .if \parts == 0
    pentary \pair
    .else
    .if \grid
    stream 0, 0(%r9), 16(%r9), 0(%r11)
    .elseif \split
    stream 0, 6(%rdi), 22(%rdi), 4(%rdi)
    .else
    stream 0, 4(%rdi), 20(%rdi), 2(%rdi)
    .endif
    .if \parts >= 3
    stream 1, 28(%rdi), 44(%rdi), 52(%rdi)
    stream 2, 56(%rdi), 72(%rdi), 54(%rdi)
    .endif
    .if \parts == 4
    stream 3, 80(%rdi), 96(%rdi), 104(%rdi)
    .endif
    ternary \parts, \pair, \split
    .endif

    /* Only scale fields enter FP conversion. Infinity and NaN propagate
     * to the checked reduction, even for all-zero codes or activations. */
    .if \grid
    movzbl (%rdi,%r10), %eax
    vmovss (%r8,%rax,4), %xmm0
    .else
    .if \split
    vmovd (%rdi), %xmm0
    .else
    .if \parts == 0
    movzwl 38(%rdi), %eax
    .else
    movzwl (%rdi), %eax
    .endif
    vmovd %eax, %xmm0
    .endif
    vcvtph2ps %xmm0, %xmm0
    .endif
    vcvtps2pd %xmm0, %ymm0
    vbroadcastsd %xmm0, %ymm1
    .if \split
    vpermq $0x55, %ymm0, %ymm0
    vfmadd231pd %ymm9, %ymm0, %ymm14
    .if \pair
    vfmadd231pd %ymm11, %ymm0, %ymm15
    .endif
    .else
    vaddpd %ymm9, %ymm8, %ymm8
    .if \pair
    vaddpd %ymm11, %ymm10, %ymm10
    .endif
    .endif
    vfmadd231pd %ymm8, %ymm1, %ymm14
    addq $1024, %rsi
    .if \pair
    vfmadd231pd %ymm10, %ymm1, %ymm15
    addq $1024, %rdx
    .endif
    .if \grid
    addq $24, %r9
    addq $2, %r11
    incq %r10
    cmpq $4, %r10
    jne .Lgroup\@
    .endif
    addq $\size, %rdi
    decq %rcx
    jne .Lblock\@
    reduce 14,0
    reduce 15,1
    vzeroupper
    ret
    .size bytespec_\name, .-bytespec_\name
    .endm

    .irp pair, 0,1
    kernel t3_1_\pair, 28,  1, \pair
    kernel p5_1_\pair, 40,  0, \pair
    kernel u27_1_\pair,80,  3, \pair
    kernel t3_2_\pair, 108, 1, \pair, 0,1
    kernel u81_1_\pair,108, 4, \pair
    kernel t3_3_\pair, 30,  1, \pair, 1
    .endr
#endif
    .section .note.GNU-stack,"",@progbits
