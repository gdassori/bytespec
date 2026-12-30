/*
 * SysV x86-64 AVX2 packed ternary inner loop.
 * Arguments: padded 32-byte payload, FP32 activations, 64-byte chunk table,
 * and count of eight-weight chunks. Return the unscaled FP64 signed sum.
 * The caller verifies ISA, finite activations, packing, and scale geometry.
 */
#if defined(__x86_64__)
    .text
    .p2align 4
    .globl bytespec_trit_dot_avx2
    .type bytespec_trit_dot_avx2,@function
bytespec_trit_dot_avx2:
    vmovdqu 0(%rdi), %xmm0
    vmovdqu 16(%rdi), %xmm1
    vpxor %ymm2, %ymm2, %ymm2
    movl $255, %eax
    vmovd %eax, %xmm5
    vpbroadcastd %xmm5, %ymm5
    movl $1, %eax
    vmovd %eax, %xmm6
    vpbroadcastd %xmm6, %ymm6
    movl $0x80000000, %eax
    vmovd %eax, %xmm7
    vpbroadcastd %xmm7, %ymm7
    vxorpd %ymm8, %ymm8, %ymm8
    vxorpd %ymm9, %ymm9, %ymm9
    testq %rcx, %rcx
    jz .Lreduce
    .p2align 4
.Lchunk:
    vmovdqu 0(%rdx), %xmm3
    vmovdqu 16(%rdx), %xmm4
    vpshufb %xmm3, %xmm0, %xmm3
    vpshufb %xmm4, %xmm1, %xmm4
    vpor %xmm4, %xmm3, %xmm3
    vpmovzxbd %xmm3, %ymm3
    vpmulld 32(%rdx), %ymm3, %ymm3
    vpand %ymm5, %ymm3, %ymm3
    vpslld $1, %ymm3, %ymm4
    vpaddd %ymm4, %ymm3, %ymm3
    vpsrld $8, %ymm3, %ymm3
    vpsubd %ymm6, %ymm3, %ymm3
    /* Sign-select activations: zero lanes vanish, negative lanes flip sign. */
    vpcmpeqd %ymm2, %ymm3, %ymm4
    vpsrad $31, %ymm3, %ymm3
    vpand %ymm7, %ymm3, %ymm3
    vxorps (%rsi), %ymm3, %ymm3
    vandnps %ymm3, %ymm4, %ymm3
    vextractf128 $1, %ymm3, %xmm4
    vcvtps2pd %xmm3, %ymm3
    vcvtps2pd %xmm4, %ymm4
    vaddpd %ymm3, %ymm8, %ymm8
    vaddpd %ymm4, %ymm9, %ymm9
    addq $32, %rsi
    addq $64, %rdx
    decq %rcx
    jnz .Lchunk
.Lreduce:
    vaddpd %ymm9, %ymm8, %ymm8
    vextractf128 $1, %ymm8, %xmm0
    vaddpd %xmm8, %xmm0, %xmm0
    vhaddpd %xmm0, %xmm0, %xmm0
    vzeroupper
    ret
    .size bytespec_trit_dot_avx2, .-bytespec_trit_dot_avx2
#endif
    .section .note.GNU-stack,"",@progbits
