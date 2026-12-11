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

float hash3(float3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
float noise3D(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash3(i + float3(0,0,0));
    float n100 = hash3(i + float3(1,0,0));
    float n010 = hash3(i + float3(0,1,0));
    float n110 = hash3(i + float3(1,1,0));
    float n001 = hash3(i + float3(0,0,1));
    float n101 = hash3(i + float3(1,0,1));
    float n011 = hash3(i + float3(0,1,1));
    float n111 = hash3(i + float3(1,1,1));
    float z0 = mix(mix(n000,n100,f.x), mix(n010,n110,f.x), f.y);
    float z1 = mix(mix(n001,n101,f.x), mix(n011,n111,f.x), f.y);
    return mix(z0,z1,f.z);
}
float cloudDensity(float3 p, bool detailed) {
    // Low-frequency domain warping creates broad, connected cloud masses.
    float3 q = p * float3(0.105, 0.19, 0.105);
    float3 warp = float3(
        noise3D(q * 0.72 + 7.1),
        noise3D(q * 0.72 + 19.4),
        noise3D(q * 0.72 + 37.8)
    ) - 0.5;
    q += warp * 0.72;

    float base = noise3D(q);
    float billows = noise3D(q * 2.15 + 11.7);
    float detailShape = noise3D(q * 4.3 + 29.1);
    float broad = base * 0.58 + billows * 0.29 + detailShape * 0.13;
    float erosion = detailed ? noise3D(q * 7.2 + 51.6) : 0.52;

    // A taller, softer vertical profile avoids a hard horizontal cloud sheet.
    float height = clamp((p.y - 30.0) / 14.0, 0.0, 1.0);
    float vertical = smoothstep(0.0, 0.12, height)
                   * (1.0 - smoothstep(0.72, 1.0, height));
    float coverage = smoothstep(0.47, 0.66, broad);
    float shape = coverage - (1.0 - erosion) * (detailed ? 0.19 : 0.10);
    return smoothstep(0.22, 0.78, shape) * vertical;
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

    // True 3D cloud volume: intersect a finite cloud slab, then integrate density along the view ray.
    if (ray.y > 0.015) {
        constexpr float cloudBase = 30.0;
        constexpr float cloudTop = 44.0;
        float t0 = (cloudBase - uniforms.cameraPosition.y) / ray.y;
        float t1 = (cloudTop - uniforms.cameraPosition.y) / ray.y;
        float tEnter = max(min(t0, t1), 0.0);
        float tExit = max(t0, t1);
        if (tExit > tEnter && tEnter < 180.0) {
            float segmentLength = min(tExit - tEnter, 180.0);
            constexpr int viewSteps = 24;
            float stepLength = segmentLength / float(viewSteps);
            float transmittance = 1.0;
            float3 cloudRadiance = float3(0.0);
            float3 sunColor = float3(1.0, 0.91, 0.76);
            float phase = 0.55 + 0.45 * pow(max(dot(ray, sunDir), 0.0), 5.0);
            for (int i = 0; i < viewSteps; ++i) {
                float t = tEnter + (float(i) + 0.5) * stepLength;
                float3 samplePosition = uniforms.cameraPosition.xyz + ray * t;
                float density = cloudDensity(samplePosition, true);
                if (density > 0.002) {
                    // Two short sunward density probes approximate volumetric self-shadowing.
                    float lightDensity = cloudDensity(samplePosition + sunDir * 1.8, false)
                                       + cloudDensity(samplePosition + sunDir * 3.8, false);
                    float powder = 1.0 - exp(-density * 1.8);
                    float sunVisibility = exp(-lightDensity * 1.25);
                    float3 ambientLight = float3(0.43, 0.52, 0.65);
                    float3 directLight = sunColor * (0.28 + 0.92 * phase) * sunVisibility;
                    float3 lighting = ambientLight * 0.72 + directLight;
                    float alpha = 1.0 - exp(-density * stepLength * 0.115);
                    cloudRadiance += transmittance * alpha * min(lighting, float3(1.18)) * mix(float3(0.78), float3(1.0), powder);
                    transmittance *= (1.0 - alpha);
                    if (transmittance < 0.025) break;
                }
            }
            sky = sky * transmittance + cloudRadiance;
        }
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
