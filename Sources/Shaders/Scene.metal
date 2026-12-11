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
vertex float4 shadowVertex(VertexIn in [[stage_in]], constant float4x4 &lightMVP [[buffer(1)]]) {
    return lightMVP * float4(in.position, 1.0);
}
vertex SceneOut sceneVertex(VertexIn in [[stage_in]], constant FrameUniforms &uniforms [[buffer(1)]]) {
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
    constexpr float2 points[3] = { float2(-1.0,-1.0), float2(3.0,-1.0), float2(-1.0,3.0) };
    SkyOut out;
    out.position = float4(points[vertexID], 1.0, 1.0);
    out.ndc = points[vertexID];
    return out;
}

float2 gradient2(float2 p) {
    float a = fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453) * 6.2831853;
    return float2(cos(a), sin(a));
}
float gradientNoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float n00 = dot(gradient2(i), f);
    float n10 = dot(gradient2(i + float2(1,0)), f - float2(1,0));
    float n01 = dot(gradient2(i + float2(0,1)), f - float2(0,1));
    float n11 = dot(gradient2(i + float2(1,1)), f - float2(1,1));
    return 0.5 + 0.5 * mix(mix(n00,n10,u.x), mix(n01,n11,u.x),u.y) * 1.4142;
}
float cloudFBM(float2 p) {
    float sum = 0.0;
    float amplitude = 0.5;
    float normalization = 0.0;
    for (uint i=0; i<6; ++i) {
        sum += gradientNoise(p) * amplitude;
        normalization += amplitude;
        p = p * 2.02 + float2(17.13, 9.21);
        amplitude *= 0.5;
    }
    return sum / normalization;
}

fragment float4 skyFragment(SkyOut in [[stage_in]], constant SkyUniforms &uniforms [[buffer(0)]]) {
    float4 farPoint = uniforms.inverseViewProjection * float4(in.ndc, 1.0, 1.0);
    float3 worldPoint = farPoint.xyz / max(abs(farPoint.w), 0.00001) * sign(farPoint.w);
    float3 ray = normalize(worldPoint - uniforms.cameraPosition.xyz);
    float3 sunDir = normalize(uniforms.sunDirection.xyz);

    float elevation = clamp(ray.y, -0.12, 1.0);
    float horizon = exp(-abs(elevation) * 5.2);
    float3 zenith = float3(0.16, 0.39, 0.68);
    float3 horizonColor = float3(0.69, 0.79, 0.88);
    float3 sky = mix(zenith, horizonColor, horizon);
    float mu = dot(ray, sunDir);
    float rayleighPhase = 0.75 * (1.0 + mu * mu);
    float g = 0.76;
    float miePhase = (1.0 - g*g) / pow(max(1.0 + g*g - 2.0*g*mu, 0.025), 1.5);
    float sunScatter = rayleighPhase * 0.025 + miePhase * 0.0018;
    sky += float3(1.0, 0.72, 0.43) * sunScatter;
    float disk = smoothstep(cos(0.009), cos(0.004), mu);
    sky = mix(sky, float3(1.0, 0.91, 0.76), disk);

    if (ray.y > 0.025) {
        constexpr float cloudAltitude = 24.0;
        float distanceToLayer = (cloudAltitude - uniforms.cameraPosition.y) / max(ray.y, 0.025);
        float3 cloudPoint = uniforms.cameraPosition.xyz + ray * distanceToLayer;
        float2 uv = cloudPoint.xz * 0.012;
        float2 warp = float2(
            cloudFBM(uv * 0.72 + float2(2.4, 8.1)),
            cloudFBM(uv * 0.72 + float2(9.2, 3.7))
        );
        float broad = cloudFBM(uv * 0.78 + (warp - 0.5) * 2.6);
        float detail = cloudFBM(uv * 2.25 + (warp - 0.5) * 3.2);
        float billow = broad + (detail - 0.5) * 0.20;
        float density = smoothstep(0.53, 0.69, billow);
        density *= smoothstep(0.025, 0.13, ray.y);
        float edge = cloudFBM(uv * 3.8 + 21.7);
        float silver = pow(max(mu, 0.0), 7.0) * 0.20;
        float3 cloudShade = float3(0.48, 0.56, 0.65);
        float3 cloudLit = float3(0.98, 0.97, 0.92) + silver;
        float3 cloudColor = mix(cloudShade, cloudLit, smoothstep(0.34, 0.72, edge + 0.22));
        sky = mix(sky, cloudColor, density * 0.96);
    }
    return float4(max(sky, 0.0), 1.0);
}

fragment float4 sceneFragment(
    SceneOut in [[stage_in]],
    constant FrameUniforms &uniforms [[buffer(1)]],
    depth2d<float> shadowMap [[texture(0)]],
    sampler shadowSampler [[sampler(0)]]) {
    float3 albedo = float3(0.43, 0.46, 0.48);
    float3 n = normalize(in.worldNormal);
    float3 l = normalize(uniforms.lightDirection.xyz);
    float ndotl = max(dot(n, l), 0.0);

    float shadow = 1.0;
    if (in.shadowPosition.w > 0.0) {
        float3 projected = in.shadowPosition.xyz / in.shadowPosition.w;
        float2 uv = float2(projected.x * 0.5 + 0.5, 0.5 - projected.y * 0.5);
        if (all(uv > 0.001) && all(uv < 0.999) && projected.z > 0.0 && projected.z < 1.0) {
            float2 texel = 1.0 / float2(shadowMap.get_width(), shadowMap.get_height());
            float bias = max(0.0012 * (1.0 - ndotl), 0.00035);
            float visibility = 0.0;
            for (int y=-1; y<=1; ++y) {
                for (int x=-1; x<=1; ++x) {
                    visibility += shadowMap.sample_compare(shadowSampler, uv + float2(x,y)*texel, projected.z - bias);
                }
            }
            shadow = visibility / 9.0;
        }
    }

    float skyFactor = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    float3 skyIrradiance = mix(float3(0.24, 0.25, 0.27), float3(0.48, 0.59, 0.72), skyFactor);
    float3 sunColor = float3(1.0, 0.93, 0.80);
    float3 direct = sunColor * ndotl * shadow * 1.35;
    float3 ambient = skyIrradiance * 0.72;
    float3 color = albedo * (ambient + direct);

    // Soft filmic shoulder keeps sunlit faces from clipping while retaining contrast.
    color = color / (1.0 + color);
    return float4(color, 1.0);
}
