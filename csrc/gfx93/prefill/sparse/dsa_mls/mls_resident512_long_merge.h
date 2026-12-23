#pragma once
#include "mls_resident512_split_kernel.h"
namespace flash::mls512_detail {
template<int Splits>
__global__ void __launch_bounds__(256)
mls512_long_merge(const Flash_fwd_mla_params_dsa params,const float* partial,const float* states) {
    constexpr int Lanes=4,Features=64,Group=4;
    using E=BFloat16;
    const int head=threadIdx.x/Lanes,part_lane=threadIdx.x%Lanes;
    const int lane=threadIdx.x%64;
    const int feature_begin=blockIdx.y*(512/Features);
    const int64_t query=blockIdx.x,batch=blockIdx.z;
    const int64_t rows=int64_t(params.b)*(params.seqlen_q/64);
    const int64_t row=batch*(params.seqlen_q/64)+query;
    auto across=[&](float value,int mask) {
        union {float f;int i;} bits;bits.f=value;
        bits.i=__builtin_amdgcn_ds_bpermute((lane^mask)*4,bits.i);
        return bits.f;
    };
    float maxima[Splits/Lanes],sums[Splits/Lanes],weights[Splits/Lanes];
    float maximum=-INFINITY;
    #pragma unroll
    for(int i=0;i<Splits/Lanes;++i) {
        const int part=i*Lanes+part_lane;
        const float* state=states+((part/Group)*rows+row)*128*Group+head*2*Group+(part%Group)*2;
        maxima[i]=state[0];sums[i]=state[1];maximum=fmaxf(maximum,maxima[i]);
    }
    #pragma unroll
    for(int mask=1;mask<Lanes;mask*=2) maximum=fmaxf(maximum,across(maximum,mask));
    float sum=0;
    #pragma unroll
    for(int i=0;i<Splits/Lanes;++i) {
        weights[i]=sums[i]==0 ? 0 : exp2f((maxima[i]-maximum)*params.scale_softmax_log2);
        sum+=sums[i]*weights[i];
    }
    #pragma unroll
    for(int mask=1;mask<Lanes;mask*=2) sum+=across(sum,mask);
    float denominator=sum;
    if(params.attn_sink && sum!=0) denominator+=expf(params.attn_sink[head]-maximum*params.scale_softmax);
    const float inverse=sum==0 ? 0 : 1.0f/denominator;
    #pragma unroll
    for(int i=0;i<Splits/Lanes;++i) weights[i]*=inverse;
    E* output=static_cast<E*>(params.o_ptr)+batch*params.o_batch_stride+query*params.o_row_stride+head*params.o_head_stride;
    #pragma unroll
    for(int chunk=0;chunk<128/Features;++chunk) {
        vec4_fp32 value={};
        #pragma unroll
        for(int i=0;i<Splits/Lanes;++i) {
            const int part=i*Lanes+part_lane;
            const auto x=*reinterpret_cast<const vec4_fp32*>(partial+((part/Group)*rows+row)*32768*Group+(int64_t(head)*512+feature_begin+chunk*4)*Group+(part%Group)*4);
            value+=x*weights[i];
        }
        #pragma unroll
        for(int mask=1;mask<Lanes;mask*=2) {
            #pragma unroll
            for(int j=0;j<4;++j) value[j]+=across(value[j],mask);
        }
        if(part_lane==0) {
            union_vec2_f16x2<E> packed;
            packed.f16x2[0]=DownCastPair<float,E>(__float2{value[0],value[1]});
            packed.f16x2[1]=DownCastPair<float,E>(__float2{value[2],value[3]});
            *reinterpret_cast<vec2_fp32*>(output+feature_begin+chunk*4)=packed.f32;
        }
    }
    if(part_lane==0 && blockIdx.y==0) {
        const bool paged=params.page_block_size>0;
        const int64_t offset=paged ? (batch*64+head)*params.max_seqlen+query : query*64+head;
        if(params.softmax_lse_ptr) static_cast<float*>(params.softmax_lse_ptr)[offset]=sum==0 ? INFINITY : maximum*params.scale_softmax+logf(sum);
        if(params.scores_max_ptr) params.scores_max_ptr[(batch*params.max_seqlen+query)*64+head]=maximum*params.scale_softmax;
    }
}

}  // namespace flash::mls512_detail
