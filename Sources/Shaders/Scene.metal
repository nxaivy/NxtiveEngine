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


struct SkyUniforms {
    float4x4 inverseViewProjection;
    float4 cameraPosition;
    float4 sunDirection;
};

struct SkyOut {
    float4 position [[position]];
    float2 ndc;
};

vertex SkyOut skyVertex(uint vertexID [[vertex_id]]) {
    constexpr float2 points[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    SkyOut out;
    out.position = float4(points[vertexID], 1.0, 1.0);
    out.ndc = points[vertexID];
    return out;
}

float hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float valueNoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float cloudNoise(float2 p) {
    float value = 0.0;
    float amplitude = 0.55;
    for (uint octave = 0; octave < 5; ++octave) {
        value += valueNoise(p) * amplitude;
        p = p * 2.03 + float2(17.1, 9.2);
        amplitude *= 0.5;
    }
    return value;
}

fragment float4 skyFragment(
    SkyOut in [[stage_in]],
    constant SkyUniforms &uniforms [[buffer(0)]]) {
    float4 farPoint = uniforms.inverseViewProjection * float4(in.ndc, 1.0, 1.0);
    float3 worldPoint = farPoint.xyz / max(farPoint.w, 0.0001);
    float3 ray = normalize(worldPoint - uniforms.cameraPosition.xyz);
    float horizon = clamp(ray.y * 0.5 + 0.5, 0.0, 1.0);
    float3 horizonColor = float3(0.78, 0.86, 0.94);
    float3 zenithColor = float3(0.19, 0.48, 0.76);
    float3 sky = mix(horizonColor, zenithColor, pow(horizon, 0.72));

    float3 sunDir = normalize(uniforms.sunDirection.xyz);
    float sunDot = dot(ray, sunDir);
    float sunDisk = smoothstep(cos(0.012), cos(0.006), sunDot);
    float sunGlow = pow(max(sunDot, 0.0), 18.0) * 0.28
                  + pow(max(sunDot, 0.0), 160.0) * 0.42;
    sky += float3(1.0, 0.72, 0.39) * sunGlow;
    sky = mix(sky, float3(1.0, 0.91, 0.72), sunDisk);

    if (ray.y > 0.035) {
        float2 cloudUV = ray.xz / max(ray.y + 0.16, 0.12);
        cloudUV = cloudUV * 1.75 + float2(3.7, -1.9);
        float broad = cloudNoise(cloudUV * 1.15);
        float detail = cloudNoise(cloudUV * 2.7 + float2(11.0, 4.0));
        float density = broad * 0.78 + detail * 0.22;
        float coverage = smoothstep(0.54, 0.72, density);
        coverage *= smoothstep(0.035, 0.20, ray.y);
        float sunLighting = max(dot(normalize(float3(0.0, 1.0, 0.0)), sunDir), 0.0);
        float3 cloudColor = mix(float3(0.57, 0.66, 0.74),
                                float3(1.0, 0.98, 0.92),
                                0.55 + 0.45 * sunLighting);
        sky = mix(sky, cloudColor, coverage * 0.94);
    }

    return float4(sky, 1.0);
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
