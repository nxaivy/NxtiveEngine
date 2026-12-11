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
    float4 cameraPosition;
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

inline int wrapIndex(int v, int period) { int r = v % period; return r < 0 ? r + period : r; }
inline float cellHash(int3 c, int period) { c = int3(wrapIndex(c.x,period),wrapIndex(c.y,period),wrapIndex(c.z,period)); return fract(sin(dot(float3(c),float3(127.1,311.7,74.7)))*43758.5453); }
inline float valueNoise3D(float3 p, int frequency) {
 float3 g=p*float(frequency); int3 i=int3(floor(g)); float3 f=fract(g); f=f*f*(3.0-2.0*f);
 float a=mix(cellHash(i,frequency),cellHash(i+int3(1,0,0),frequency),f.x);
 float b=mix(cellHash(i+int3(0,1,0),frequency),cellHash(i+int3(1,1,0),frequency),f.x);
 float c=mix(cellHash(i+int3(0,0,1),frequency),cellHash(i+int3(1,0,1),frequency),f.x);
 float d=mix(cellHash(i+int3(0,1,1),frequency),cellHash(i+int3(1,1,1),frequency),f.x);
 return mix(mix(a,b,f.y),mix(c,d,f.y),f.z);
}
inline float worley3D(float3 p, int frequency) {
 float3 g=p*float(frequency); int3 base=int3(floor(g)); float nearest=10.0;
 for(int z=-1;z<=1;++z) for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x) {
  int3 cell=base+int3(x,y,z);
  float3 feature=float3(cellHash(cell+int3(17,3,11),frequency),cellHash(cell+int3(29,7,19),frequency),cellHash(cell+int3(43,13,23),frequency));
  float3 delta=float3(cell)+feature-g; nearest=min(nearest,dot(delta,delta));
 } return 1.0-saturate(sqrt(nearest)*0.57735);
}
kernel void generateCloudNoise(texture3d<float, access::write> output [[texture(0)]], uint3 gid [[thread_position_in_grid]]) {
 if(gid.x>=output.get_width()||gid.y>=output.get_height()||gid.z>=output.get_depth()) return;
 float3 p=(float3(gid)+0.5)/float3(output.get_width(),output.get_height(),output.get_depth());
 float perlin=valueNoise3D(p,4)*0.57+valueNoise3D(p,8)*0.29+valueNoise3D(p,16)*0.14;
 output.write(float4(perlin,worley3D(p,8),worley3D(p,16),worley3D(p,32)),gid);
}

float noise3D(float3 p);
kernel void generateCurlNoise(texture3d<float, access::write> output [[texture(0)]], uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= output.get_width() || gid.y >= output.get_height() || gid.z >= output.get_depth()) return;
    float3 p = (float3(gid) + 0.5) / float3(output.get_width(), output.get_height(), output.get_depth());
    float e = 1.0 / 32.0;
    float3 v = float3(
        noise3D(p * 5.0 + float3(11.0, 0.0, 0.0)),
        noise3D(p * 5.0 + float3(0.0, 23.0, 0.0)),
        noise3D(p * 5.0 + float3(0.0, 0.0, 37.0)));
    float3 curl = float3(
        (noise3D((p + float3(0,e,0))*5.0 + float3(0,0,37.0)) - noise3D((p-float3(0,e,0))*5.0 + float3(0,0,37.0))) -
        (noise3D((p + float3(0,0,e))*5.0 + float3(0,23.0,0)) - noise3D((p-float3(0,0,e))*5.0 + float3(0,23.0,0))),
        (noise3D((p + float3(0,0,e))*5.0 + float3(11.0,0,0)) - noise3D((p-float3(0,0,e))*5.0 + float3(11.0,0,0))) -
        (noise3D((p + float3(e,0,0))*5.0 + float3(0,0,37.0)) - noise3D((p-float3(e,0,0))*5.0 + float3(0,0,37.0))),
        (noise3D((p + float3(e,0,0))*5.0 + float3(0,23.0,0)) - noise3D((p-float3(e,0,0))*5.0 + float3(0,23.0,0))) -
        (noise3D((p + float3(0,e,0))*5.0 + float3(11.0,0,0)) - noise3D((p-float3(0,e,0))*5.0 + float3(11.0,0,0))));
    output.write(float4(normalize(curl + 1e-4) * 0.5 + 0.5, 1.0), gid);
}
kernel void generateWeatherMap(texture2d<float, access::write> output [[texture(0)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= output.get_width() || gid.y >= output.get_height()) return;
    float2 uv = (float2(gid) + 0.5) / float2(output.get_width(), output.get_height());
    float2 p = uv * 8.0;
    float2 warp = float2(valueNoise3D(float3(p * 0.7, 0.13), 4), valueNoise3D(float3(p * 0.7 + 19.7, 0.27), 4)) - 0.5;
    float2 warped = p + warp * 1.8;
    float broad = valueNoise3D(float3(warped * 0.42, 0.31), 4);
    float detail = valueNoise3D(float3(warped * 1.15, 0.49), 8);
    float type = valueNoise3D(float3((p + warp) * 0.31, 0.73), 4);
    output.write(float4(saturate(broad * 0.78 + detail * 0.22), saturate(detail), type, 1.0), gid);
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
float cloudMacroDensity(float3 p, texture2d<float> weatherTexture, sampler weatherSampler) {
    float2 uv = fract(p.xz * 0.00062 + 0.5);
    float4 weather = weatherTexture.sample(weatherSampler, uv);
    float coverage = smoothstep(0.34, 0.68, weather.r);
    float h = clamp((p.y - 78.0) / 76.0, 0.0, 1.0);
    float cap = mix(0.58, 0.99, weather.g);
    return coverage * smoothstep(0.005, 0.12, h) * (1.0 - smoothstep(cap - 0.12, cap + 0.035, h));
}
float cloudDensity(float3 p, texture3d<float> volume, texture3d<float> curlTexture, texture2d<float> weatherTexture, sampler volumeSampler, sampler weatherSampler) {
    float2 worldXZ = p.xz;
    float2 weatherUV = fract(worldXZ * 0.00062 + 0.5);
    float4 weather = weatherTexture.sample(weatherSampler, weatherUV);
    float2 warp = float2(noise3D(float3(worldXZ * 0.00072 + 13.1, 2.7)),
                         noise3D(float3(worldXZ * 0.00072 - 27.4, 8.3))) - 0.5;
    float2 macroUV = fract(weatherUV + warp * 0.11);
    weather = weatherTexture.sample(weatherSampler, macroUV);
    float coverage = smoothstep(0.34, 0.68, weather.r);
    if (coverage < 0.025) return 0.0;

    float height = clamp((p.y - 78.0) / 76.0, 0.0, 1.0);
    float cloudType = weather.b;
    float stratus = smoothstep(0.0, 0.30, cloudType) * (1.0 - smoothstep(0.34, 0.52, cloudType));
    float cumulus = smoothstep(0.22, 0.55, cloudType) * (1.0 - smoothstep(0.68, 0.86, cloudType));
    float cumulonimbus = smoothstep(0.62, 0.92, cloudType);
    float baseProfile = mix(smoothstep(0.005, 0.11, height), smoothstep(0.02, 0.23, height), cumulonimbus);
    float cap = mix(0.58, 0.99, weather.g);
    cap = mix(cap, 0.48 + cumulonimbus * 0.50, cumulonimbus);
    float topProfile = 1.0 - smoothstep(cap - 0.12, cap + 0.035, height);
    float vertical = baseProfile * topProfile;
    vertical = mix(vertical, smoothstep(0.01,0.12,height) * (1.0-smoothstep(0.55,0.67,height)), stratus * 0.75);

    float3 curlUV = fract(float3(worldXZ.x * 0.0023, p.y * 0.012, worldXZ.y * 0.0023));
    float3 curl = curlTexture.sample(volumeSampler, curlUV).xyz * 2.0 - 1.0;
    float2 warpedXZ = worldXZ + warp * 48.0 + curl.xz * 7.0;
    float angle = 0.7986355;
    float2 rotated = float2(cos(angle)*warpedXZ.x-sin(angle)*warpedXZ.y,
                            sin(angle)*warpedXZ.x+cos(angle)*warpedXZ.y);
    float3 uvA = fract(float3(rotated.x*0.0083, p.y*0.021, rotated.y*0.0083));
    float3 uvB = fract(float3((warpedXZ.x+warpedXZ.y*0.41)*0.0137, p.y*0.029,
                              (warpedXZ.y-warpedXZ.x*0.23)*0.0137)+0.371);
    float4 a=volume.sample(volumeSampler,uvA);
    float4 b=volume.sample(volumeSampler,uvB);
    float baseA=a.r*0.58+(1.0-a.g)*0.27+(1.0-a.b)*0.15;
    float baseB=b.r*0.58+(1.0-b.g)*0.27+(1.0-b.b)*0.15;
    float baseShape=mix(baseA,baseB,0.37);
    float erosion=mix(1.0-a.a,1.0-b.a,0.5)*0.12;
    float edgeErosion=(1.0-coverage)*0.52 + erosion + length(curl.xz)*0.045;
    float body=smoothstep(0.43,0.68,baseShape-edgeErosion);
    float towerBoost=1.0+cumulonimbus*0.28;
    return saturate(body*coverage*vertical*towerBoost);
}

fragment float4 skyFragment(SkyOut in [[stage_in]], constant SkyUniforms &uniforms [[buffer(0)]],
    texture3d<float> cloudNoise [[texture(0)]], texture3d<float> curlNoise [[texture(1)]],
    texture2d<float> weatherMap [[texture(2)]], sampler cloudNoiseSampler [[sampler(0)]]) {
    float4 farPoint=uniforms.inverseViewProjection*float4(in.ndc,1.0,1.0);
    float3 worldPoint=farPoint.xyz/max(abs(farPoint.w),0.00001)*sign(farPoint.w);
    float3 ray=normalize(worldPoint-uniforms.cameraPosition.xyz);
    float3 sunDir=normalize(uniforms.sunDirection.xyz);
    float elevation=clamp(ray.y,-0.12,1.0);
    float horizon=exp(-abs(elevation)*5.2);
    float3 sky=mix(float3(0.16,0.39,0.68),float3(0.69,0.79,0.88),horizon);
    float mu=dot(ray,sunDir);
    float rayleigh=0.75*(1.0+mu*mu);
    float g=0.76;
    float mie=(1.0-g*g)/pow(max(1.0+g*g-2.0*g*mu,0.025),1.5);
    sky+=float3(1.0,0.72,0.43)*(rayleigh*0.009+mie*0.00035);
    float sunAngle=acos(clamp(mu,-1.0,1.0));
    float disk=1.0-smoothstep(0.012,0.022,sunAngle);
    float innerGlow=exp(-sunAngle*105.0);
    float midGlow=exp(-sunAngle*34.0);
    float outerGlow=exp(-sunAngle*12.0);
    float haloRing=exp(-pow((sunAngle-0.075)/0.035,2.0));
    sky+=float3(1.0,0.76,0.48)*(innerGlow*0.18+midGlow*0.065+outerGlow*0.035+haloRing*0.012);
    sky=mix(sky,float3(2.0,1.8,1.55),disk);

    if(ray.y>0.015) {
        constexpr float cloudBase=75.0, cloudTop=145.0;
        float t0=(cloudBase-uniforms.cameraPosition.y)/ray.y;
        float t1=(cloudTop-uniforms.cameraPosition.y)/ray.y;
        float tEnter=max(min(t0,t1),0.0), tExit=max(t0,t1);
        if(tExit>tEnter && tEnter<900.0) {
            float segmentLength=min(tExit-tEnter,900.0);
            constexpr int viewSteps=48;
            float stepLength=segmentLength/float(viewSteps);
            float jitter=fract(sin(dot(in.ndc*float2(127.1,311.7),float2(12.9898,78.233)))*43758.5453);
            float transmittance=1.0;
            float3 radiance=float3(0.0);
            float3 sunColor=float3(0.91,0.84,0.72);
            float cosTheta=dot(-ray,sunDir);
            float phaseForward=(1.0-g*g)/pow(max(1.0+g*g-2.0*g*cosTheta,0.02),1.5);
            float gb=-0.28;
            float phaseBack=(1.0-gb*gb)/pow(max(1.0+gb*gb-2.0*gb*cosTheta,0.02),1.5);
            float phase=0.78*phaseForward+0.22*phaseBack;
            for(int i=0;i<viewSteps;++i) {
                float t=tEnter+(float(i)+jitter)*stepLength;
                float3 pos=uniforms.cameraPosition.xyz+ray*t;
                // Coarse empty-space probe: only enter expensive density and lighting when the macro body exists.
                float3 coarsePos=pos+ray*(stepLength*1.5);
                float coarse=cloudMacroDensity(coarsePos,weatherMap,cloudNoiseSampler);
                if(coarse>0.018) {
                    float density=cloudDensity(pos,cloudNoise,curlNoise,weatherMap,cloudNoiseSampler,cloudNoiseSampler);
                    if(density>0.002) {
                        float height=saturate((pos.y-cloudBase)/(cloudTop-cloudBase));
                        float opticalDepth=0.0;
                        float golden=2.39996323;
                        float3 helper=abs(sunDir.y)<0.94 ? float3(0.0,1.0,0.0) : float3(1.0,0.0,0.0);
                        float3 coneTangent=normalize(cross(sunDir,helper));
                        float3 coneBitangent=normalize(cross(sunDir,coneTangent));
                        for(int k=0;k<5;++k) {
                            float fk=float(k)+0.5;
                            float radius=(0.10+0.045*fk)*fk;
                            float angle=golden*fk;
                            float3 coneOffset=(coneTangent*cos(angle)+coneBitangent*sin(angle))*radius;
                            float3 lightPos=pos+sunDir*(2.0+fk*2.2)+coneOffset;
                            float ld=cloudDensity(lightPos,cloudNoise,curlNoise,weatherMap,cloudNoiseSampler,cloudNoiseSampler);
                            opticalDepth+=ld*(1.0+0.12*fk);
                        }
                        float sunVisibility=exp(-opticalDepth*0.72);
                        float powder=1.0-exp(-density*2.0);
                        float multi0=exp(-opticalDepth*0.70);
                        float multi1=exp(-opticalDepth*1.45)*0.48;
                        float multi2=exp(-opticalDepth*2.35)*0.22;
                        float multi3=exp(-opticalDepth*3.4)*0.10;
                        float multiScatter=multi0+multi1+multi2+multi3;
                        half h16=half(height);
                        half visibility16=half(sunVisibility);
                        half phase16=half(phase);
                        half3 ambient16=mix(half3(0.22h,0.27h,0.34h),half3(0.50h,0.57h,0.66h),h16);
                        half groundBounce16=(1.0h-h16)*0.18h;
                        half ao16=0.55h+0.45h*saturate(h16*1.35h);
                        half scatter16=half(multiScatter);
                        half3 direct16=half3(sunColor)*(0.16h+phase16*0.19h)*visibility16*scatter16;
                        half3 silver16=half3(sunColor)*pow(1.0h-visibility16,2.0h)*0.10h;
                        half3 lighting16=(ambient16*ao16+direct16+silver16+half3(0.48h,0.31h,0.19h)*groundBounce16)*(0.82h+0.18h*pow(1.0h-visibility16,2.0h));
                        float alpha=1.0-exp(-density*stepLength*0.075);
                        radiance+=transmittance*alpha*float3(min(lighting16,half3(1.1h)))*mix(0.78,1.0,pow(powder,0.45));
                        transmittance*=1.0-alpha;
                        if(transmittance<0.01) break;
                    }
                }
            }
            sky=sky*transmittance+radiance;
        }
    }
    return float4(max(sky,0.0),1.0);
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
    float3 sunColor = float3(0.90, 0.84, 0.73);
    float3 direct = sunColor * ndotl * shadow * 0.92;
    float3 ambient = skyIrradiance * 0.72;
    float3 color = albedo * (ambient + direct);

    // Distance fog: progressively blends distant geometry into the horizon atmosphere.
    float cameraDistance = distance(in.worldPosition, uniforms.cameraPosition.xyz);
    float fog = smoothstep(12.0, 58.0, cameraDistance) * 0.82;
    float3 atmosphere = float3(0.61, 0.73, 0.84);
    color = mix(color, atmosphere, fog);

    return float4(color, 1.0);
}


// MARK: - HDR post processing
struct PostVertexOut { float4 position [[position]]; float2 uv; };

kernel void bloomDownsample(texture2d<float, access::read> source [[texture(0)]],
                            texture2d<float, access::write> destination [[texture(1)]],
                            constant float &threshold [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= destination.get_width() || gid.y >= destination.get_height()) return;
    uint2 base = gid * 2;
    float3 sum = float3(0.0);
    float weightSum = 0.0;
    for (uint y=0; y<2; ++y) for (uint x=0; x<2; ++x) {
        uint2 p = min(base + uint2(x,y), uint2(source.get_width()-1, source.get_height()-1));
        float3 c = source.read(p).rgb;
        float lum = max(max(c.r,c.g),c.b);
        if (threshold > 0.0) {
            float knee = threshold * 0.5;
            float soft = clamp(lum - threshold + knee, 0.0, 2.0*knee);
            soft = soft * soft / max(4.0*knee, 0.0001);
            float contribution = max(lum-threshold, soft) / max(lum, 0.0001);
            c *= contribution;
        }
        // Karis weighting suppresses isolated bright samples before they alias into lower mips.
        float karis = 1.0 / (1.0 + max(max(c.r,c.g),c.b));
        sum += c * karis;
        weightSum += karis;
    }
    destination.write(float4(sum / max(weightSum,0.0001),1.0),gid);
}

kernel void bloomUpsample(texture2d<float, access::sample> low [[texture(0)]],
                          texture2d<float, access::sample> high [[texture(1)]],
                          texture2d<float, access::write> output [[texture(2)]],
                          sampler linearSampler [[sampler(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= output.get_width() || gid.y >= output.get_height()) return;
    float2 uv = (float2(gid)+0.5)/float2(output.get_width(),output.get_height());
    float2 texel = 1.0/float2(high.get_width(),high.get_height());
    float3 tent = high.sample(linearSampler,uv).rgb * 4.0;
    tent += high.sample(linearSampler,uv+float2(texel.x,0)).rgb;
    tent += high.sample(linearSampler,uv-float2(texel.x,0)).rgb;
    tent += high.sample(linearSampler,uv+float2(0,texel.y)).rgb;
    tent += high.sample(linearSampler,uv-float2(0,texel.y)).rgb;
    tent += high.sample(linearSampler,uv+texel).rgb * 0.5;
    tent += high.sample(linearSampler,uv-texel).rgb * 0.5;
    tent += high.sample(linearSampler,uv+float2(texel.x,-texel.y)).rgb * 0.5;
    tent += high.sample(linearSampler,uv+float2(-texel.x,texel.y)).rgb * 0.5;
    float3 base = low.sample(linearSampler,uv).rgb;
    float3 bloom = (low.get_width() == output.get_width() && high.get_width() == output.get_width())
        ? base : tent / 10.0 + base;
    output.write(float4(bloom,1.0),gid);
}

kernel void lensFlare(texture2d<float, access::sample> source [[texture(0)]],
                      texture2d<float, access::write> output [[texture(1)]],
                      sampler linearSampler [[sampler(0)]],
                      constant float4 &sunScreen [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= output.get_width() || gid.y >= output.get_height()) return;
    if (sunScreen.z < 0.5) {
        output.write(float4(0.0), gid);
        return;
    }
    float2 uv = (float2(gid) + 0.5) / float2(output.get_width(), output.get_height());
    float2 sunUV = sunScreen.xy;
    float2 axis = sunUV - uv;
    float3 ghosts = float3(0.0);
    constexpr float positions[5] = {-0.72, -0.38, 0.28, 0.62, 1.0};
    for (uint i = 0; i < 5; ++i) {
        float2 ghostUV = uv + axis * positions[i];
        float2 ca = float2(0.0012 + float(i) * 0.00045, 0.0);
        float r = source.sample(linearSampler, ghostUV + ca).r;
        float g = source.sample(linearSampler, ghostUV).g;
        float b = source.sample(linearSampler, ghostUV - ca).b;
        float falloff = pow(saturate(1.0 - length(ghostUV - sunUV) * 0.8), 2.0);
        ghosts += float3(r, g, b) * falloff * 0.13;
    }
    float radial = length(uv - sunUV);
    float halo = exp(-pow((radial - 0.19) / 0.045, 2.0)) * 0.13;
    float star = pow(saturate(1.0 - abs(axis.x * axis.y) * 42.0), 10.0) * 0.025;
    float3 sourceGlow = source.sample(linearSampler, sunUV).rgb * exp(-radial * 11.0) * 0.12;
    output.write(float4(ghosts + halo * float3(1.0, 0.72, 0.48) + star + sourceGlow, 1.0), gid);
}

kernel void lensFlareBlur(texture2d<float, access::read> source [[texture(0)]],
                          texture2d<float, access::write> output [[texture(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if(gid.x>=output.get_width()||gid.y>=output.get_height()) return;
    float3 sum=float3(0.0); float total=0.0;
    constexpr float weights[5]={1.0,4.0,6.0,4.0,1.0};
    for(int y=-2;y<=2;++y) for(int x=-2;x<=2;++x) {
        uint2 p=uint2(clamp(int2(gid)+int2(x,y),int2(0),int2(source.get_width()-1,source.get_height()-1)));
        float w=weights[x+2]*weights[y+2];
        sum+=source.read(p).rgb*w; total+=w;
    }
    output.write(float4(sum/total,1.0),gid);
}

inline float3 acesToneMap(float3 x) {
    return saturate((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14));
}
inline float3 linearToSRGB(float3 x) {
    x=max(x,0.0);
    return select(12.92*x,1.055*pow(x,1.0/2.4)-0.055,x>0.0031308);
}
kernel void finalComposite(texture2d<float, access::sample> scene [[texture(0)]],
                           texture2d<float, access::sample> bloom [[texture(1)]],
                           texture2d<float, access::sample> flare [[texture(2)]],
                           texture2d<float, access::write> output [[texture(3)]],
                           sampler linearSampler [[sampler(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if(gid.x>=output.get_width()||gid.y>=output.get_height()) return;
    float2 uv=(float2(gid)+0.5)/float2(output.get_width(),output.get_height());
    float3 hdr=scene.sample(linearSampler,uv).rgb;
    float3 bloomColor=bloom.sample(linearSampler,uv).rgb*0.42;
    float3 flareColor=flare.sample(linearSampler,uv).rgb*0.38;
    float3 mapped=acesToneMap(hdr+bloomColor+flareColor);
    output.write(float4(linearToSRGB(mapped),1.0),gid);
}
