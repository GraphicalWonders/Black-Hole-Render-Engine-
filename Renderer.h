#pragma once

#include <directx/d3dx12.h>   // from DirectX-Headers (pulls in d3d12.h)
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <initializer_list>
#include <utility>

#include "SceneConstants.h"

struct SDL_Window;

using Microsoft::WRL::ComPtr;

class Renderer {
public:
    static constexpr UINT kFrameCount = 3;

    // bloom chain: level 0 is half the screen size, every next level is half of the one before
    static constexpr UINT kBloomLevels = 6;

    // fluid grid for the disk turbulence, x = angle around the disk, y = ln(radius)
    // must match FNP and FNU in the shader, kFluidPhi has to be a power of two
    static constexpr UINT kFluidPhi   = 512;
    static constexpr UINT kFluidU     = 288;
    static constexpr UINT kFluidModes = kFluidPhi / 2 + 1;   // number of frequencies in the poisson solve

    // every compute pass gets its own block of 4 descriptors: [0] output uav, [1] [2] [3] inputs
    static constexpr UINT kSlotsPerBlock = 4;

    // where each pass has its descriptor block in the heap
    static constexpr UINT kBlockTrace   = 0;                                // 2 blocks, one for each fluid texture that can be the newest
    static constexpr UINT kBlockDown    = 2;                                // kBloomLevels blocks
    static constexpr UINT kBlockUp      = kBlockDown + kBloomLevels;        // kBloomLevels - 1 blocks
    static constexpr UINT kBlockTonemap = kBlockUp + kBloomLevels - 1;
    static constexpr UINT kBlockFluid   = kBlockTonemap + 1;                // see FluidBlock below

    // offsets inside the fluid blocks. "2" means one block for each of the two ping pong textures
    enum FluidBlock : UINT {
        FB_DFT_FWD = 0,     // 2 blocks
        FB_TRIDIAG = 2,
        FB_DFT_INV = 3,
        FB_VEL     = 4,
        FB_ADVECT  = 5,     // 2 blocks
        FB_CORRECT = 7,     // 2 blocks
        FB_INIT    = 9,
        FB_COUNT   = 10
    };

    static constexpr UINT kPassBlocks = kBlockFluid + FB_COUNT;

    bool Init(SDL_Window* window, uint32_t width, uint32_t height);
    void Resize(uint32_t width, uint32_t height);
    void Render(const SceneConstants& scene);
    bool ReloadShaders();           // recompiles shaders/blackhole.hlsl; keeps old pipelines on failure
    void Shutdown();

    void SetVSync(bool enabled) { m_vsync = enabled; }

private:
    // a texture that remembers which state it is in, so the fluid passes can just say what they need
    struct Tex {
        ComPtr<ID3D12Resource> res;
        D3D12_RESOURCE_STATES  state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    };

    // one slot of a descriptor block. a null res makes a null descriptor
    struct Bind {
        ID3D12Resource* res = nullptr;
        DXGI_FORMAT     format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    };

    void CreateBackbufferViews();
    void CreateTargets(uint32_t w, uint32_t h);
    void CreateFluid();
    void CreateRootSignature();
    bool BuildPipelines();
    bool CompileShader(const char* entry, ComPtr<ID3DBlob>& out);
    void WaitForFence(UINT64 value);
    void Flush();

    glm::uvec2 LevelSize(UINT level) const;
    D3D12_GPU_DESCRIPTOR_HANDLE BlockGpuHandle(UINT block) const;
    void WriteBlock(UINT block, Bind uav, Bind s0, Bind s1, Bind s2);

    // records one compute pass: sets constants and descriptors, then dispatches
    void RunPass(ID3D12PipelineState* pso, UINT block, const PassConstants& pc, UINT groupsX, UINT groupsY);
    // puts fluid textures in the states a pass needs (only adds a barrier when the state is different)
    void Use(std::initializer_list<std::pair<Tex*, D3D12_RESOURCE_STATES>> list);
    void FluidStep(float dt);
    void FluidInit();

    ComPtr<IDXGIFactory6>      m_factory;
    ComPtr<ID3D12Device>       m_device;
    ComPtr<ID3D12CommandQueue> m_queue;
    ComPtr<IDXGISwapChain3>    m_swapchain;

    ComPtr<ID3D12DescriptorHeap> m_rtvHeap;
    UINT m_rtvSize = 0;
    std::array<ComPtr<ID3D12Resource>, kFrameCount> m_backbuffers;

    // hdr = ray marcher output, ldr = tonemapped image that gets copied to the backbuffer
    ComPtr<ID3D12DescriptorHeap> m_srvHeap;   // shader-visible, kPassBlocks blocks of kSlotsPerBlock descriptors
    UINT m_srvSize = 0;
    ComPtr<ID3D12Resource> m_hdr;
    ComPtr<ID3D12Resource> m_ldr;
    uint32_t m_width = 0, m_height = 0;

    // bloom targets. down = the shrunk levels, up = the levels on the way back up.
    // the smallest level has no up texture, its down texture is used instead
    std::array<ComPtr<ID3D12Resource>, kBloomLevels>     m_bloomDown;
    std::array<ComPtr<ID3D12Resource>, kBloomLevels - 1> m_bloomUp;

    // fluid textures, made once since they do not depend on the window size
    // m_q holds the vorticity (x) and the dye (y), two of them because a step reads one and writes the other
    Tex m_q[2];
    Tex m_qHat;      // first guess of the advection step
    Tex m_vel;       // velocity of the stirring flow (on top of the orbital motion)
    Tex m_specA;     // poisson solve: frequencies of the vorticity
    Tex m_specB;     // poisson solve: frequencies of the stream function
    Tex m_psi;       // stream function
    UINT  m_qCur = 0;            // which of the two m_q has the newest state
    float m_fluidTime = 0.0f;    // seconds of simulated time
    float m_lastTime = -1.0f;    // scene.time of the previous frame
    float m_fluidAccum = 0.0f;   // time that has passed but is not simulated yet
    bool  m_fluidReady = false;
    UINT  m_warmupLeft = 0;      // extra steps still to run so the flow is already stirred when you start

    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12PipelineState> m_psoTrace;
    ComPtr<ID3D12PipelineState> m_psoDownFirst;
    ComPtr<ID3D12PipelineState> m_psoDown;
    ComPtr<ID3D12PipelineState> m_psoUp;
    ComPtr<ID3D12PipelineState> m_psoTonemap;
    // init, dft forward, tridiagonal solve, dft inverse, velocity, advect, correct
    std::array<ComPtr<ID3D12PipelineState>, 7> m_psoFluid;

    std::array<ComPtr<ID3D12CommandAllocator>, kFrameCount> m_allocators;
    ComPtr<ID3D12GraphicsCommandList> m_cmdList;

    ComPtr<ID3D12Fence> m_fence;
    HANDLE m_fenceEvent = nullptr;
    UINT64 m_fenceValue = 0;
    std::array<UINT64, kFrameCount> m_frameFenceValues{};
    UINT m_frameIndex = 0;

    bool m_tearingSupported = false;
    bool m_vsync = true;
};
