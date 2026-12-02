#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <glm/glm.hpp>

// must match cbuffer Scene in the shader, sent as 24 root constants (96 bytes)
// distances are in Schwarzschild radii: horizon at 1, photon sphere at 1.5, ISCO at 3 (spin 0)
struct SceneConstants {
    glm::vec3  camPos;      float time;
    glm::vec3  camRight;    float tanHalfFov;
    glm::vec3  camUp;       float aspect;        // filled in by Renderer
    glm::vec3  camForward;  float exposure;
    glm::uvec2 resolution;                        // filled in by Renderer
    float      diskInner;   float diskOuter;
    float      bloomThreshold; float bloomIntensity;   // hdr value where bloom starts, how strongly it is added
    float      bloomScatter;   float spin;             // glow width (0 to 1), spin a / M (-0.998 to 0.998, negative = against the hole)
};
static_assert(sizeof(SceneConstants) == 96, "SceneConstants must match the HLSL cbuffer layout");

// per pass settings, must match cbuffer PassInfo in the shader
// sizes are used by the bloom and fluid passes, dt and simTime only by the fluid passes
struct PassConstants {
    glm::uvec2 dstSize;
    glm::uvec2 srcSize;
    float      dt;          // fluid time step in seconds
    float      simTime;     // how long the fluid has been running, drives the random stirring
    float      pad0, pad1;
};
static_assert(sizeof(PassConstants) == 32, "PassConstants must match the HLSL cbuffer layout");
