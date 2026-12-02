#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>

#include "Renderer.h"

// orbit camera around the black hole, distances are in Schwarzschild radii
struct OrbitCamera {
    float yaw = 0.0f;
    float pitch = 0.15f;      // slightly above the disk plane
    float radius = 20.0f;
    float fovY = glm::radians(60.0f);

    void Apply(SceneConstants& sc) const
    {
        const float cp = std::cos(pitch), sp = std::sin(pitch);
        const glm::vec3 pos(radius * cp * std::sin(yaw), radius * sp, -radius * cp * std::cos(yaw));
        const glm::vec3 forward = -glm::normalize(pos);
        const glm::vec3 right = glm::normalize(glm::cross(glm::vec3(0, 1, 0), forward));
        const glm::vec3 up = glm::cross(forward, right);

        sc.camPos = pos;
        sc.camForward = forward;
        sc.camRight = right;
        sc.camUp = up;
        sc.tanHalfFov = std::tan(fovY * 0.5f);
    }
};

// radius of the ISCO (innermost stable circular orbit) in Schwarzschild radii, the disk starts here
// spin = a / M, negative = the disk goes against the spin of the hole
// spin 0 gives 3 rs (6 M), spin 0.998 gives about 0.62 rs (1.24 M)
static float IscoRadius(float spin)
{
    const float chi = std::abs(spin);
    const float z1 = 1.0f + std::cbrt(1.0f - chi * chi) * (std::cbrt(1.0f + chi) + std::cbrt(1.0f - chi));
    const float z2 = std::sqrt(3.0f * chi * chi + z1 * z1);
    const float root = std::sqrt((3.0f - z1) * (3.0f + z1 + 2.0f * z2));
    const float rInM = (spin >= 0.0f) ? 3.0f + z2 - root : 3.0f + z2 + root;
    return 0.5f * rInM;    // M = 0.5 rs
}

// keeps what was logged so a failed start can be shown in a message box (a windowed exe has no console)
static std::string g_log;

static void SDLCALL LogToBuffer(void*, int, SDL_LogPriority, const char* message)
{
    std::fprintf(stderr, "%s\n", message);
    if (g_log.size() < 4000) { g_log += message; g_log += '\n'; }
}

int main(int, char**)
{
    SDL_SetLogOutputFunction(LogToBuffer, nullptr);

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_Log("SDL_Init failed: %s", SDL_GetError());
        return 1;
    }

    SDL_Window* window = SDL_CreateWindow("Black Hole", 1280, 720, SDL_WINDOW_RESIZABLE);
    if (!window) {
        SDL_Log("SDL_CreateWindow failed: %s", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    int exitCode = 0;
    Renderer renderer;

    try {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(window, &w, &h);
        if (!renderer.Init(window, (uint32_t)w, (uint32_t)h)) {
            SDL_Log("Renderer init failed");
            exitCode = 1;
        }

        bool running = (exitCode == 0);
        bool minimized = false;
        bool vsync = true;
        OrbitCamera cam;

        SceneConstants scene{};
        scene.exposure = 1.0f;
        scene.spin = 0.0f;
        scene.diskInner = IscoRadius(scene.spin);
        scene.diskOuter = 14.0f;
        scene.bloomThreshold = 1.0f;   // hdr value where bloom starts
        scene.bloomScatter = 0.7f;     // how wide the glow spreads

        bool bloomOn = true;
        const float bloomStrength = 0.3f;

        SDL_Log("Controls: drag LMB = orbit, wheel = zoom, left/right arrows = spin, 0 = reset spin, "
                "R = reload shader, B = bloom, V = vsync, Esc = quit");

        const Uint64 startTicks = SDL_GetTicks();
        Uint64 fpsTicks = startTicks;
        Uint64 lastTicks = startTicks;
        int fpsFrames = 0;

        while (running) {
            SDL_Event e;
            while (SDL_PollEvent(&e)) {
                switch (e.type) {
                case SDL_EVENT_QUIT:
                    running = false;
                    break;
                case SDL_EVENT_KEY_DOWN:
                    if (e.key.repeat) break;
                    if (e.key.key == SDLK_ESCAPE) running = false;
                    if (e.key.key == SDLK_V) {
                        vsync = !vsync;
                        renderer.SetVSync(vsync);
                    }
                    if (e.key.key == SDLK_R) renderer.ReloadShaders();
                    if (e.key.key == SDLK_B) bloomOn = !bloomOn;
                    if (e.key.key == SDLK_0) scene.spin = 0.0f;
                    break;
                case SDL_EVENT_MOUSE_MOTION:
                    if (e.motion.state & SDL_BUTTON_LMASK) {
                        cam.yaw   -= e.motion.xrel * 0.005f;
                        cam.pitch += e.motion.yrel * 0.005f;
                        cam.pitch = std::clamp(cam.pitch, -1.5f, 1.5f);
                    }
                    break;
                case SDL_EVENT_MOUSE_WHEEL:
                    cam.radius *= std::pow(0.9f, e.wheel.y);
                    cam.radius = std::clamp(cam.radius, 2.0f, 100.0f);
                    break;
                case SDL_EVENT_WINDOW_MINIMIZED:
                    minimized = true;
                    break;
                case SDL_EVENT_WINDOW_RESTORED:
                    minimized = false;
                    break;
                case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                    renderer.Resize((uint32_t)e.window.data1, (uint32_t)e.window.data2);
                    break;
                default:
                    break;
                }
            }

            if (minimized) {
                SDL_Delay(16);
                continue;
            }

            const Uint64 nowTicks = SDL_GetTicks();
            const float dt = (nowTicks - lastTicks) / 1000.0f;
            lastTicks = nowTicks;

            // left/right arrows change the spin, the disk starts at the ISCO of the current spin
            const bool* keys = SDL_GetKeyboardState(nullptr);
            if (keys[SDL_SCANCODE_RIGHT]) scene.spin += 0.4f * dt;
            if (keys[SDL_SCANCODE_LEFT])  scene.spin -= 0.4f * dt;
            scene.spin = std::clamp(scene.spin, -0.998f, 0.998f);
            scene.diskInner = IscoRadius(scene.spin);

            scene.time = (nowTicks - startTicks) / 1000.0f;
            scene.bloomIntensity = bloomOn ? bloomStrength : 0.0f;
            cam.Apply(scene);
            renderer.Render(scene);

            static bool firstFrame = true;
            if (firstFrame) {
                SDL_Log("first frame presented");
                firstFrame = false;
            }

            ++fpsFrames;
            const Uint64 now = SDL_GetTicks();
            if (now - fpsTicks >= 500) {
                char title[128];
                std::snprintf(title, sizeof(title), "Black Hole  |  %.1f FPS  |  r = %.1f rs  |  spin = %.2f",
                              fpsFrames * 1000.0 / double(now - fpsTicks), cam.radius, scene.spin);
                SDL_SetWindowTitle(window, title);
                fpsTicks = now;
                fpsFrames = 0;
            }
        }
    }
    catch (const std::exception& ex) {
        SDL_Log("Fatal: %s", ex.what());
        exitCode = 1;
    }
    catch (...) {
        SDL_Log("Fatal: unknown exception");
        exitCode = 1;
    }

    // shutdown waits for the gpu, which can throw if the device is gone
    try {
        renderer.Shutdown();
    }
    catch (const std::exception& ex) {
        SDL_Log("Shutdown failed: %s", ex.what());
    }
    SDL_DestroyWindow(window);
    if (exitCode != 0)
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Black Hole", g_log.c_str(), nullptr);
    SDL_Quit();
    return exitCode;
}
