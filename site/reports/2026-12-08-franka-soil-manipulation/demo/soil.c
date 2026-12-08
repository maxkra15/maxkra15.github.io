// SPDX-License-Identifier: BSD-3-Clause
// Adapted from the conservative height-field soil update in Isaac Lab.
// Browser demonstrator for the soil height field and a projective TSDF.
#define NX 64
#define NY 50
#define NZ 34
#define CELLS (NX*NY)
#define NVOXELS (CELLS*NZ)
#define DX 0.0109375f
#define DY 0.0112f
#define DZ 0.004f
#define BASE 0.052f
#define RADIUS 0.015f
#define HALF_PAD 0.013f
#define TRUNCATION 0.016f

static float height[CELLS], moved[CELLS], fused[CELLS];
static float tsdf[NVOXELS], weight[NVOXELS];
static float depth[CELLS], observed[CELLS];
static float tool_x, tool_y, tool_z;
static int step_count;

static float min(float a, float b) { return a < b ? a : b; }
static float max(float a, float b) { return a > b ? a : b; }
static float clamp(float v, float a, float b) { return min(max(v, a), b); }
static float absf(float x) { return x < 0.f ? -x : x; }
static float sqrtf(float x) { return __builtin_sqrtf(x); }
static float flux(float d, float limit) {
    return (d < 0.f ? -1.f : 1.f) * max(absf(d) - limit, 0.f);
}

#define EXPORT __attribute__((visibility("default")))
EXPORT int cols(void) { return NX; }
EXPORT int rows(void) { return NY; }
EXPORT float base_level(void) { return BASE; }
EXPORT float *surface(void) { return height; }
EXPORT float *reconstruction(void) { return fused; }
EXPORT float *measurement(void) { return depth; }
EXPORT float *visibility(void) { return observed; }

EXPORT void reset(float x, float y) {
    tool_x = x; tool_y = y; tool_z = BASE + .05f; step_count = 0;
    for (int i = 0; i < CELLS; ++i) {
        height[i] = BASE;
        fused[i] = -1.f;
        depth[i] = -1.f;
        observed[i] = 0.f;
    }
    for (int i = 0; i < NVOXELS; ++i) { tsdf[i] = 0.f; weight[i] = 0.f; }
}

EXPORT void clear_fusion(void) {
    for (int i = 0; i < CELLS; ++i) fused[i] = -1.f;
    for (int i = 0; i < NVOXELS; ++i) { tsdf[i] = 0.f; weight[i] = 0.f; }
}

EXPORT void soil_step(float x, float y, float z) {
    const float travel_x = x - tool_x, travel_y = y - tool_y;
    const float length = sqrtf(travel_x*travel_x + travel_y*travel_y);
    const float ux = length > 0.00001f ? travel_x / length : 1.f;
    const float uy = length > 0.00001f ? travel_y / length : 0.f;
    const float ax = -uy, ay = ux;
    for (int i = 0; i < CELLS; ++i) moved[i] = height[i];
    for (int iy = 0; iy < NY; ++iy) for (int ix = 0; ix < NX; ++ix) {
        const int i = iy*NX + ix;
        const float cx = (ix + .5f)*DX, cy = (iy + .5f)*DY;
        const float t = length > .00001f ? clamp(((cx-tool_x)*ux+(cy-tool_y)*uy)/length, 0.f, 1.f) : 1.f;
        const float hx = cx - (tool_x + t*travel_x), hy = cy - (tool_y + t*travel_y);
        const float cap = clamp(hx*ax+hy*ay, -HALF_PAD, HALF_PAD);
        const float rx = hx - cap*ax, ry = hy - cap*ay;
        const float radius2 = rx*rx+ry*ry;
        if (radius2 > RADIUS*RADIUS) continue;
        const float bottom = max(tool_z + (z-tool_z)*t + RADIUS - sqrtf(RADIUS*RADIUS-radius2), 0.f);
        const float removed = max(height[i] - bottom, 0.f);
        if (removed <= 0.f) continue;
        float dir_x = ux, dir_y = uy;
        if (length <= .00001f) {
            const float radial = sqrtf(hx*hx + hy*hy);
            if (radial > .00001f) { dir_x = hx/radial; dir_y = hy/radial; }
        }
        const float reach = RADIUS + HALF_PAD*absf(ax*dir_x+ay*dir_y) + .75f*max(DX,DY);
        const float dist = max(reach - ((cx-x)*dir_x+(cy-y)*dir_y), 0.f);
        const float fx = clamp((cx+dist*dir_x)/DX - .5f, 0.f, NX-1);
        const float fy = clamp((cy+dist*dir_y)/DY - .5f, 0.f, NY-1);
        const int tx = (int)fx, ty = (int)fy;
        moved[i] -= removed;
        for (int by = 0; by < 2; ++by) for (int bx = 0; bx < 2; ++bx) {
            const float wx = bx == 0 ? 1.f-(fx-tx) : fx-tx;
            const float wy = by == 0 ? 1.f-(fy-ty) : fy-ty;
            const int dest_x = tx+bx < NX ? tx+bx : NX-1;
            const int dest_y = ty+by < NY ? ty+by : NY-1;
            moved[dest_y*NX+dest_x] += removed*wx*wy;
        }
    }
    for (int iteration = 0; iteration < 8; ++iteration) {
        for (int iy = 0; iy < NY; ++iy) for (int ix = 0; ix < NX; ++ix) {
            const int i = iy*NX+ix;
            const float h = moved[i];
            const float sum = flux(moved[ix > 0 ? i-1 : i]-h, .58f*DX)
                + flux(moved[ix < NX-1 ? i+1 : i]-h, .58f*DX)
                + flux(moved[iy > 0 ? i-NX : i]-h, .58f*DY)
                + flux(moved[iy < NY-1 ? i+NX : i]-h, .58f*DY);
            height[i] = h + .24f*sum;
        }
        if (iteration < 7) for (int i = 0; i < CELLS; ++i) moved[i] = height[i];
    }
    tool_x = x; tool_y = y; tool_z = z;
}

EXPORT void integrate_depth(int occlusion, float memory) {
    memory = clamp(memory, 1.f, 40.f);
    ++step_count;
    for (int iy = 0; iy < NY; ++iy) for (int ix = 0; ix < NX; ++ix) {
        const int i = iy*NX+ix;
        const float x = (ix+.5f)*DX, y = (iy+.5f)*DY;
        const float shadow_x = tool_x + .035f, shadow_y = tool_y - .025f;
        const float dhx = x-shadow_x, dhy = y-shadow_y;
        const float arm_x = .63f, arm_y = -.10f;
        const float ax = arm_x-shadow_x, ay = arm_y-shadow_y;
        const float t = clamp((dhx*ax+dhy*ay)/(ax*ax+ay*ay), 0.f, 1.f);
        const float rx = dhx-ax*t, ry = dhy-ay*t;
        const int visible = !occlusion || (dhx*dhx+dhy*dhy > .051f*.051f && rx*rx+ry*ry > .027f*.027f);
        observed[i] = (float)visible;
        const float noise = ((float)(((ix*139+iy*719+step_count*157) ^ (ix*iy*109)) & 1023)/511.5f - 1.f)*.00065f;
        depth[i] = visible ? height[i]+noise : -1.f;
        if (visible) for (int iz = 0; iz < NZ; ++iz) {
            const int id = i*NZ+iz;
            const float distance = ((iz+.5f)*DZ - depth[i])/TRUNCATION;
            if (distance < -1.f) continue;
            const float prev = min(weight[id], memory-1.f);
            tsdf[id] = (prev*tsdf[id] + min(distance,1.f))/(prev+1.f);
            weight[id] = min(prev+1.f, memory);
        }
        fused[i] = -1.f;
        for (int iz = NZ-1; iz > 0; --iz) {
            const int id = i*NZ+iz;
            if (weight[id-1] > 0.f && weight[id] > 0.f && tsdf[id-1] <= 0.f && tsdf[id] > 0.f) {
                fused[i] = (iz-.5f - tsdf[id-1]/(tsdf[id]-tsdf[id-1]))*DZ;
                break;
            }
        }
    }
}
