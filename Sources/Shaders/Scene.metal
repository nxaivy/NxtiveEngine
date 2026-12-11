#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 position [[attribute(0)]];
    float3 normal [[attribute(1)]];
};

struct FrameUniforms {
    float4x4 modelViewProjection;
    float4x4 model;
    float4x4 lightViewProjection;
    float4 lightDirection;
};

struct SceneOut {
    float4 position [[position]];
    float3 worldPosition;
    float3 worldNormal;
    float4 shadowPosition;
};

vertex float4 shadowVertex(
    VertexIn in [[stage_in]],
    constant float4x4 &lightMVP [[buffer(1)]]) {
    return lightMVP * float4(in.position, 1.0);
}

vertex SceneOut sceneVertex(
    VertexIn in [[stage_in]],
    constant FrameUniforms &uniforms [[buffer(1)]]) {
    SceneOut out;
    float4 world = uniforms.model * float4(in.position, 1.0);
    out.position = uniforms.modelViewProjection * float4(in.position, 1.0);
    out.worldPosition = world.xyz;
    out.worldNormal = normalize((uniforms.model * float4(in.normal, 0.0)).xyz);
    out.shadowPosition = uniforms.lightViewProjection * world;
    return out;
}

fragment float4 sceneFragment(
    SceneOut in [[stage_in]],
    constant FrameUniforms &uniforms [[buffer(1)]],
    depth2d<float> shadowMap [[texture(0)]],
    sampler shadowSampler [[sampler(0)]]) {

    float3 baseColor = float3(0.43, 0.46, 0.48);
    float3 n = normalize(in.worldNormal);
    float3 toLight = normalize(uniforms.lightDirection.xyz);
    float diffuse = max(dot(n, toLight), 0.0);

    float3 projected = in.shadowPosition.xyz / in.shadowPosition.w;
    float2 shadowUV = float2(projected.x * 0.5 + 0.5, 0.5 - projected.y * 0.5);
    float shadow = 1.0;
    if (all(shadowUV >= 0.0) && all(shadowUV <= 1.0) && projected.z >= 0.0 && projected.z <= 1.0) {
        shadow = shadowMap.sample_compare(shadowSampler, shadowUV, projected.z - 0.0018);
    }

    float lighting = 0.30 + diffuse * shadow * 0.78;
    float3 color = baseColor * lighting;
    return float4(color, 1.0);
}
