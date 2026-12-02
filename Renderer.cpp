#include "Renderer.h"

#include <SDL3/SDL.h>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "dxguid.lib")
#pragma comment(lib, "d3dcompiler.lib")

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

// throws with the hex error code and the line number, so the console shows what failed
#define HR(expr)                                                                   \
    do {                                                                           \
        HRESULT _hr = (expr);                                                      \
        if (FAILED(_hr)) {                                                         \
            char _msg[512];                                                        \
            std::snprintf(_msg, sizeof(_msg), "D3D/DXGI call failed (0x%08X, line %d): %s", \
                          (unsigned)_hr, __LINE__, #expr);                         \
            throw std::runtime_error(_msg);                                        \
        }                                                                          \
    } while (0)

static constexpr DXGI_FORMAT kBackbufferFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
static constexpr DXGI_FORMAT kHdrFormat        = DXGI_FORMAT_R16G16B16A16_FLOAT;
static constexpr DXGI_FORMAT kLdrFormat        = DXGI_FORMAT_R8G8B8A8_UNORM;  // must match backbuffer for CopyResource
static constexpr DXGI_FORMAT kFluidFormat      = DXGI_FORMAT_R32G32B32A32_FLOAT;  // 32 bit, 16 bit would lose the small per step changes

// looks in the working directory first, then next to the exe
static std::wstring Utf8ToWide(const char* s)
{
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

static std::filesystem::path FindShader()
{
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates = { fs::path("shaders") / "blackhole.hlsl" };
    if (const char* base = SDL_GetBasePath()) {
        fs::path b = Utf8ToWide(base);
        candidates.push_back(b / "shaders" / "blackhole.hlsl");
        candidates.push_back(b / ".." / "shaders" / "blackhole.hlsl");
        candidates.push_back(b / ".." / ".." / "shaders" / "blackhole.hlsl");
    }
    for (auto& c : candidates) {
        std::error_code ec;
        if (fs::exists(c, ec)) return fs::weakly_canonical(c, ec);
    }
    return {};
}

bool Renderer::Init(SDL_Window* window, uint32_t width, uint32_t height)
{
    HWND hwnd = (HWND)SDL_GetPointerProperty(
        SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
    if (!hwnd) {
        SDL_Log("Failed to get HWND from SDL window");
        return false;
    }

    UINT factoryFlags = 0;
#ifdef _DEBUG
    {
        ComPtr<ID3D12Debug> debug;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
            debug->EnableDebugLayer();
            factoryFlags |= DXGI_CREATE_FACTORY_DEBUG;
        }
    }
#endif

    HR(CreateDXGIFactory2(factoryFlags, IID_PPV_ARGS(&m_factory)));

    // pick the fastest hardware adapter that supports feature level 12.0
    ComPtr<IDXGIAdapter4> adapter;
    for (UINT i = 0;
         SUCCEEDED(m_factory->EnumAdapterByGpuPreference(
             i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)));
         ++i)
    {
        DXGI_ADAPTER_DESC3 desc{};
        adapter->GetDesc3(&desc);
        if (!(desc.Flags & DXGI_ADAPTER_FLAG3_SOFTWARE) &&
            SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0,
                                        __uuidof(ID3D12Device), nullptr)))
            break;
        adapter.Reset();
    }
    if (!adapter) {
        SDL_Log("No suitable D3D12 adapter found");
        return false;
    }
    {
        DXGI_ADAPTER_DESC3 desc{};
        adapter->GetDesc3(&desc);
        SDL_Log("GPU: %ls", desc.Description);
    }

    HR(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&m_device)));

#ifdef _DEBUG
    {
        // print the debug layer messages to the console so we can read them,
        // a break would just close the window
        ComPtr<ID3D12InfoQueue1> infoQueue1;
        DWORD callbackCookie = 0;
        if (SUCCEEDED(m_device.As(&infoQueue1))) {
            HR(infoQueue1->RegisterMessageCallback(
                [](D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY severity, D3D12_MESSAGE_ID,
                   LPCSTR text, void*)
                {
                    if (severity <= D3D12_MESSAGE_SEVERITY_WARNING)
                        SDL_Log("D3D12 (severity %d): %s", (int)severity, text);
                },
                D3D12_MESSAGE_CALLBACK_FLAG_NONE, nullptr, &callbackCookie));
        }
        else {
            // older system: fall back to breaking in the debugger
            ComPtr<ID3D12InfoQueue> infoQueue;
            if (SUCCEEDED(m_device.As(&infoQueue))) {
                infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, TRUE);
                infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, TRUE);
            }
        }
    }
#endif

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    HR(m_device->CreateCommandQueue(&qd, IID_PPV_ARGS(&m_queue)));

    BOOL tearing = FALSE;
    if (SUCCEEDED(m_factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                                                 &tearing, sizeof(tearing))))
        m_tearingSupported = tearing == TRUE;

    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = width;
    sd.Height = height;
    sd.Format = kBackbufferFormat;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = kFrameCount;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = m_tearingSupported ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;

    ComPtr<IDXGISwapChain1> sc1;
    HR(m_factory->CreateSwapChainForHwnd(m_queue.Get(), hwnd, &sd, nullptr, nullptr, &sc1));
    HR(m_factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER));
    HR(sc1.As(&m_swapchain));
    m_frameIndex = m_swapchain->GetCurrentBackBufferIndex();

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    hd.NumDescriptors = kFrameCount;
    HR(m_device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&m_rtvHeap)));
    m_rtvSize = m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    CreateBackbufferViews();

    D3D12_DESCRIPTOR_HEAP_DESC sh{};
    sh.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    sh.NumDescriptors = kPassBlocks * kSlotsPerBlock;
    sh.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    HR(m_device->CreateDescriptorHeap(&sh, IID_PPV_ARGS(&m_srvHeap)));
    m_srvSize = m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    m_width = width;
    m_height = height;
    CreateFluid();                  // before the targets: the trace pass reads the fluid
    CreateTargets(width, height);

    for (auto& a : m_allocators)
        HR(m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)));
    HR(m_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_allocators[0].Get(),
                                   nullptr, IID_PPV_ARGS(&m_cmdList)));
    HR(m_cmdList->Close());

    HR(m_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence)));
    m_fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!m_fenceEvent) return false;

    CreateRootSignature();
    if (!BuildPipelines()) return false;

    return true;
}

void Renderer::CreateBackbufferViews()
{
    CD3DX12_CPU_DESCRIPTOR_HANDLE handle(m_rtvHeap->GetCPUDescriptorHandleForHeapStart());
    for (UINT i = 0; i < kFrameCount; ++i) {
        HR(m_swapchain->GetBuffer(i, IID_PPV_ARGS(&m_backbuffers[i])));
        m_device->CreateRenderTargetView(m_backbuffers[i].Get(), nullptr, handle);
        handle.Offset(1, m_rtvSize);
    }
}

glm::uvec2 Renderer::LevelSize(UINT level) const
{
    // level 0 is half the screen, level 1 a quarter and so on, never smaller than 1 pixel
    return glm::uvec2(std::max(1u, m_width >> (level + 1)),
                      std::max(1u, m_height >> (level + 1)));
}

D3D12_GPU_DESCRIPTOR_HANDLE Renderer::BlockGpuHandle(UINT block) const
{
    return CD3DX12_GPU_DESCRIPTOR_HANDLE(m_srvHeap->GetGPUDescriptorHandleForHeapStart(),
                                         (INT)(block * kSlotsPerBlock), m_srvSize);
}

// writes the four descriptors of one pass block: [0] output uav, [1] [2] [3] input srvs.
// a null res makes a null descriptor, used for slots a pass does not read
void Renderer::WriteBlock(UINT block, Bind uav, Bind s0, Bind s1, Bind s2)
{
    auto slot = [&](UINT index)
    {
        return CD3DX12_CPU_DESCRIPTOR_HANDLE(m_srvHeap->GetCPUDescriptorHandleForHeapStart(),
                                             (INT)(block * kSlotsPerBlock + index), m_srvSize);
    };

    D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
    ud.Format = uav.format;
    ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    m_device->CreateUnorderedAccessView(uav.res, nullptr, &ud, slot(0));

    const Bind srvs[3] = { s0, s1, s2 };
    for (UINT i = 0; i < 3; ++i) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = srvs[i].format;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sd.Texture2D.MipLevels = 1;
        m_device->CreateShaderResourceView(srvs[i].res, &sd, slot(1 + i));
    }
}

void Renderer::CreateTargets(uint32_t w, uint32_t h)
{
    // LevelSize reads these, so set them before making the bloom textures
    m_width = w;
    m_height = h;

    m_hdr.Reset();
    m_ldr.Reset();
    for (auto& r : m_bloomDown) r.Reset();
    for (auto& r : m_bloomUp) r.Reset();

    CD3DX12_HEAP_PROPERTIES heap(D3D12_HEAP_TYPE_DEFAULT);

    // every target starts in the uav state and is put back there at the end of each frame
    auto makeTarget = [&](ComPtr<ID3D12Resource>& out, DXGI_FORMAT format, UINT tw, UINT th)
    {
        auto desc = CD3DX12_RESOURCE_DESC::Tex2D(format, tw, th, 1, 1, 1, 0,
                                                 D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        HR(m_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&out)));
    };

    makeTarget(m_hdr, kHdrFormat, w, h);
    makeTarget(m_ldr, kLdrFormat, w, h);
    for (UINT k = 0; k < kBloomLevels; ++k) {
        glm::uvec2 s = LevelSize(k);
        makeTarget(m_bloomDown[k], kHdrFormat, s.x, s.y);
    }
    for (UINT k = 0; k + 1 < kBloomLevels; ++k) {
        glm::uvec2 s = LevelSize(k);
        makeTarget(m_bloomUp[k], kHdrFormat, s.x, s.y);
    }

    const Bind none{ nullptr, kHdrFormat };
    const Bind hdr{ m_hdr.Get(), kHdrFormat };
    const UINT last = kBloomLevels - 1;

    // trace blocks: writes hdr, reads the fluid dye. two blocks because the newest fluid state
    // is in m_q[0] on some frames and in m_q[1] on others
    for (UINT p = 0; p < 2; ++p)
        WriteBlock(kBlockTrace + p, hdr, Bind{ m_q[p].res.Get(), kFluidFormat }, none, none);

    // shrink blocks. level 0 reads the hdr image, the others read the level before
    for (UINT k = 0; k < kBloomLevels; ++k) {
        Bind src = (k == 0) ? hdr : Bind{ m_bloomDown[k - 1].Get(), kHdrFormat };
        WriteBlock(kBlockDown + k, Bind{ m_bloomDown[k].Get(), kHdrFormat }, src, none, none);
    }

    // grow blocks. reads the shrunk level of the same size (a)
    // and the smaller level that is already done (b)
    for (UINT k = 0; k + 1 < kBloomLevels; ++k) {
        ID3D12Resource* smaller = (k + 1 == last) ? m_bloomDown[last].Get() : m_bloomUp[k + 1].Get();
        WriteBlock(kBlockUp + k, Bind{ m_bloomUp[k].Get(), kHdrFormat },
                   Bind{ m_bloomDown[k].Get(), kHdrFormat }, Bind{ smaller, kHdrFormat }, none);
    }

    WriteBlock(kBlockTonemap, Bind{ m_ldr.Get(), kLdrFormat },
               hdr, Bind{ m_bloomUp[0].Get(), kHdrFormat }, none);
}

// the fluid grid is made once, it does not depend on the window size
void Renderer::CreateFluid()
{
    // the dye is read with linear filtering as 32 bit floats, check that this gpu can do it
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{};
    fs.Format = kFluidFormat;
    if (SUCCEEDED(m_device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs))) &&
        !(fs.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE))
        SDL_Log("warning: this gpu cannot sample RGBA32F textures, the fluid will not look right");

    CD3DX12_HEAP_PROPERTIES heap(D3D12_HEAP_TYPE_DEFAULT);
    auto make = [&](Tex& t, DXGI_FORMAT format, UINT tw, UINT th)
    {
        auto desc = CD3DX12_RESOURCE_DESC::Tex2D(format, tw, th, 1, 1, 1, 0,
                                                 D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        HR(m_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&t.res)));
        t.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    };

    make(m_q[0], kFluidFormat, kFluidPhi, kFluidU);
    make(m_q[1], kFluidFormat, kFluidPhi, kFluidU);
    make(m_qHat, kFluidFormat, kFluidPhi, kFluidU);
    make(m_vel,  kHdrFormat,   kFluidPhi, kFluidU);
    make(m_specA, kFluidFormat, kFluidModes, kFluidU);
    make(m_specB, kFluidFormat, kFluidModes, kFluidU);
    make(m_psi,  DXGI_FORMAT_R32_FLOAT, kFluidPhi, kFluidU);

    m_qCur = 0;
    m_fluidTime = 0.0f;
    m_fluidReady = false;

    const Bind none{ nullptr, kHdrFormat };
    auto q   = [&](UINT p) { return Bind{ m_q[p].res.Get(), kFluidFormat }; };
    const Bind hat { m_qHat.res.Get(),  kFluidFormat };
    const Bind vel { m_vel.res.Get(),   kHdrFormat };
    const Bind specA{ m_specA.res.Get(), kFluidFormat };
    const Bind specB{ m_specB.res.Get(), kFluidFormat };
    const Bind psi { m_psi.res.Get(),   DXGI_FORMAT_R32_FLOAT };

    for (UINT p = 0; p < 2; ++p) {
        WriteBlock(kBlockFluid + FB_DFT_FWD + p, specA, q(p), none, none);
        WriteBlock(kBlockFluid + FB_ADVECT + p,  hat,   q(p), vel, none);
        WriteBlock(kBlockFluid + FB_CORRECT + p, q(1 - p), q(p), vel, hat);   // reads q[p], writes the other one
    }
    WriteBlock(kBlockFluid + FB_TRIDIAG, specB, specA, none, none);
    WriteBlock(kBlockFluid + FB_DFT_INV, psi,   specB, none, none);
    WriteBlock(kBlockFluid + FB_VEL,     vel,   psi,   none, none);
    WriteBlock(kBlockFluid + FB_INIT,    q(0),  none,  none, none);
}

void Renderer::RunPass(ID3D12PipelineState* pso, UINT block, const PassConstants& pc, UINT groupsX, UINT groupsY)
{
    m_cmdList->SetPipelineState(pso);
    m_cmdList->SetComputeRoot32BitConstants(1, sizeof(PassConstants) / 4, &pc, 0);
    m_cmdList->SetComputeRootDescriptorTable(2, BlockGpuHandle(block));
    m_cmdList->Dispatch(groupsX, groupsY, 1);
}

void Renderer::Use(std::initializer_list<std::pair<Tex*, D3D12_RESOURCE_STATES>> list)
{
    std::vector<D3D12_RESOURCE_BARRIER> barriers;
    for (const auto& entry : list) {
        Tex* t = entry.first;
        if (t->state != entry.second) {
            barriers.push_back(CD3DX12_RESOURCE_BARRIER::Transition(t->res.Get(), t->state, entry.second));
            t->state = entry.second;
        }
    }
    if (!barriers.empty())
        m_cmdList->ResourceBarrier((UINT)barriers.size(), barriers.data());
}

void Renderer::FluidInit()
{
    PassConstants pc{};
    pc.dstSize = glm::uvec2(kFluidPhi, kFluidU);
    Use({ { &m_q[0], D3D12_RESOURCE_STATE_UNORDERED_ACCESS } });
    RunPass(m_psoFluid[0].Get(), kBlockFluid + FB_INIT, pc, (kFluidPhi + 7) / 8, (kFluidU + 7) / 8);
    m_qCur = 0;
    m_fluidTime = 0.0f;
}

// this is the Navier-Stokes turbulence, one step of stable fluids in the vorticity form
// 1. stream function psi from the vorticity (dft along the angle, tridiagonal solve along the radius)
// 2. stirring velocity from psi
// 3. move vorticity and dye along the flow and add the random stirring
void Renderer::FluidStep(float dt)
{
    const D3D12_RESOURCE_STATES kUav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    const D3D12_RESOURCE_STATES kSrv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const UINT p = m_qCur;
    const UINT gridX = (kFluidPhi + 7) / 8, gridY = (kFluidU + 7) / 8;
    const UINT modeX = (kFluidModes + 7) / 8;

    PassConstants pc{};
    pc.dt = dt;
    pc.simTime = m_fluidTime;
    pc.srcSize = glm::uvec2(kFluidPhi, kFluidU);

    // poisson solve
    pc.dstSize = glm::uvec2(kFluidModes, kFluidU);
    Use({ { &m_q[p], kSrv }, { &m_specA, kUav } });
    RunPass(m_psoFluid[1].Get(), kBlockFluid + FB_DFT_FWD + p, pc, modeX, gridY);

    pc.dstSize = glm::uvec2(kFluidModes, 1);        // one thread per frequency
    Use({ { &m_specA, kSrv }, { &m_specB, kUav } });
    RunPass(m_psoFluid[2].Get(), kBlockFluid + FB_TRIDIAG, pc, modeX, 1);

    pc.dstSize = glm::uvec2(kFluidPhi, kFluidU);
    Use({ { &m_specB, kSrv }, { &m_psi, kUav } });
    RunPass(m_psoFluid[3].Get(), kBlockFluid + FB_DFT_INV, pc, gridX, gridY);

    // velocity
    Use({ { &m_psi, kSrv }, { &m_vel, kUav } });
    RunPass(m_psoFluid[4].Get(), kBlockFluid + FB_VEL, pc, gridX, gridY);

    // advection: a first guess, then the MacCormack correction which also adds the stirring
    Use({ { &m_q[p], kSrv }, { &m_vel, kSrv }, { &m_qHat, kUav } });
    RunPass(m_psoFluid[5].Get(), kBlockFluid + FB_ADVECT + p, pc, gridX, gridY);

    Use({ { &m_q[p], kSrv }, { &m_vel, kSrv }, { &m_qHat, kSrv }, { &m_q[1 - p], kUav } });
    RunPass(m_psoFluid[6].Get(), kBlockFluid + FB_CORRECT + p, pc, gridX, gridY);

    m_qCur = 1 - p;
    m_fluidTime += dt;
}

void Renderer::CreateRootSignature()
{
    // 0: b0 = SceneConstants as root constants (same for the whole frame)
    // 1: b1 = PassConstants as root constants (changes per pass)
    // 2: descriptor table with u0 (output) and t0, t1, t2 (inputs).
    // s0 is a static linear clamp sampler, s1 is linear with wrap in x (the angle around the disk) and clamp in y
    CD3DX12_DESCRIPTOR_RANGE ranges[2];
    ranges[0].Init(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0);
    ranges[1].Init(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0);

    CD3DX12_ROOT_PARAMETER params[3];
    params[0].InitAsConstants(sizeof(SceneConstants) / 4, 0);
    params[1].InitAsConstants(sizeof(PassConstants) / 4, 1);
    params[2].InitAsDescriptorTable(2, ranges);

    CD3DX12_STATIC_SAMPLER_DESC samplers[2] = {
        CD3DX12_STATIC_SAMPLER_DESC(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
        CD3DX12_STATIC_SAMPLER_DESC(1, D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                                    D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
    };

    CD3DX12_ROOT_SIGNATURE_DESC rsd(3, params, 2, samplers, D3D12_ROOT_SIGNATURE_FLAG_NONE);

    ComPtr<ID3DBlob> blob, err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) {
        throw std::runtime_error(std::string("Root signature: ") +
                                 (err ? (const char*)err->GetBufferPointer() : "unknown error"));
    }
    HR(m_device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                     IID_PPV_ARGS(&m_rootSig)));
}

bool Renderer::CompileShader(const char* entry, ComPtr<ID3DBlob>& out)
{
    static std::filesystem::path path;
    path = FindShader();
    if (path.empty()) {
        SDL_Log("Could not find shaders/blackhole.hlsl (looked in working dir and next to the exe)");
        return false;
    }

    UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
#ifdef _DEBUG
    flags |= D3DCOMPILE_DEBUG;
#endif

    ComPtr<ID3DBlob> err;
    HRESULT hr = D3DCompileFromFile(path.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                    entry, "cs_5_0", flags, 0, &out, &err);
    if (FAILED(hr)) {
        SDL_Log("Shader compile failed (%s):\n%s", entry,
                err ? (const char*)err->GetBufferPointer() : "no error message (file unreadable?)");
        return false;
    }
    return true;
}

bool Renderer::BuildPipelines()
{
    // order matches the psos array below
    constexpr int kCount = 12;
    const char* entries[kCount] = {
        "CSMain", "CSBloomDownFirst", "CSBloomDown", "CSBloomUp", "CSTonemap",
        "CSFluidInit", "CSFluidDftFwd", "CSFluidTridiag", "CSFluidDftInv",
        "CSFluidVel", "CSFluidAdvect", "CSFluidCorrect"
    };

    // compile and build everything first, only swap the pipelines in if all of it worked
    ComPtr<ID3DBlob> blobs[kCount];
    ComPtr<ID3D12PipelineState> psos[kCount];

    for (int i = 0; i < kCount; ++i) {
        if (!CompileShader(entries[i], blobs[i]))
            return false;
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = m_rootSig.Get();
    for (int i = 0; i < kCount; ++i) {
        pd.CS = { blobs[i]->GetBufferPointer(), blobs[i]->GetBufferSize() };
        HR(m_device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psos[i])));
    }

    m_psoTrace     = psos[0];
    m_psoDownFirst = psos[1];
    m_psoDown      = psos[2];
    m_psoUp        = psos[3];
    m_psoTonemap   = psos[4];
    for (int i = 0; i < 7; ++i)
        m_psoFluid[i] = psos[5 + i];
    return true;
}

bool Renderer::ReloadShaders()
{
    Flush();   // old PSOs may still be in flight
    bool ok = BuildPipelines();
    SDL_Log(ok ? "Shaders reloaded" : "Shader reload failed, keeping previous version");
    return ok;
}

void Renderer::WaitForFence(UINT64 value)
{
    if (m_fence->GetCompletedValue() < value) {
        HR(m_fence->SetEventOnCompletion(value, m_fenceEvent));
        WaitForSingleObject(m_fenceEvent, INFINITE);
    }
}

void Renderer::Flush()
{
    const UINT64 value = ++m_fenceValue;
    HR(m_queue->Signal(m_fence.Get(), value));
    WaitForFence(value);
}

void Renderer::Resize(uint32_t width, uint32_t height)
{
    if (!m_swapchain || width == 0 || height == 0) return;

    Flush();
    for (auto& bb : m_backbuffers) bb.Reset();
    m_frameFenceValues.fill(m_fenceValue);

    const UINT flags = m_tearingSupported ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    HR(m_swapchain->ResizeBuffers(0, width, height, DXGI_FORMAT_UNKNOWN, flags));
    m_frameIndex = m_swapchain->GetCurrentBackBufferIndex();
    CreateBackbufferViews();

    m_width = width;
    m_height = height;
    CreateTargets(width, height);
}

void Renderer::Render(const SceneConstants& scene)
{
    WaitForFence(m_frameFenceValues[m_frameIndex]);

    SceneConstants c = scene;
    c.resolution = glm::uvec2(m_width, m_height);
    c.aspect = float(m_width) / float(m_height);

    auto& alloc = m_allocators[m_frameIndex];
    HR(alloc->Reset());
    HR(m_cmdList->Reset(alloc.Get(), nullptr));

    ID3D12Resource* bb = m_backbuffers[m_frameIndex].Get();

    ID3D12DescriptorHeap* heaps[] = { m_srvHeap.Get() };
    m_cmdList->SetDescriptorHeaps(1, heaps);
    m_cmdList->SetComputeRootSignature(m_rootSig.Get());
    m_cmdList->SetComputeRoot32BitConstants(0, sizeof(SceneConstants) / 4, &c, 0);

    const D3D12_RESOURCE_STATES kUav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    const D3D12_RESOURCE_STATES kSrv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const glm::uvec2 fullSize(m_width, m_height);
    const UINT last = kBloomLevels - 1;

    auto runPass = [&](ID3D12PipelineState* pso, UINT block, glm::uvec2 dst, glm::uvec2 src)
    {
        PassConstants pc{};
        pc.dstSize = dst;
        pc.srcSize = src;
        RunPass(pso, block, pc, (dst.x + 7) / 8, (dst.y + 7) / 8);
    };

    auto transition = [&](std::initializer_list<ID3D12Resource*> list,
                          D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
    {
        std::vector<D3D12_RESOURCE_BARRIER> barriers;
        for (ID3D12Resource* r : list)
            barriers.push_back(CD3DX12_RESOURCE_BARRIER::Transition(r, from, to));
        m_cmdList->ResourceBarrier((UINT)barriers.size(), barriers.data());
    };

    // at the start of the frame every bloom texture is in the uav state (the fluid textures keep track themselves)

    // step the fluid forward by the time since the last frame
    float dt = (m_lastTime < 0.0f) ? 0.0f : scene.time - m_lastTime;
    m_lastTime = scene.time;
    dt = std::clamp(dt, 0.0f, 0.05f);                 // a long hitch should not make a huge step

    if (!m_fluidReady) {
        FluidInit();
        m_fluidReady = true;
        m_warmupLeft = 240;                           // 8 seconds of stirring, spread over the first frames
    }
    if (m_warmupLeft > 0) {
        const UINT now = std::min(m_warmupLeft, 30u);
        for (UINT i = 0; i < now; ++i) FluidStep(1.0f / 30.0f);
        m_warmupLeft -= now;
    }
    // the fluid does not need more than 120 steps per second, so with a very fast frame rate time is collected
    // over a few frames first. this keeps the cost of the simulation from growing with the frame rate
    m_fluidAccum += dt;
    if (m_fluidAccum >= 1.0f / 120.0f) {
        FluidStep(m_fluidAccum);
        m_fluidAccum = 0.0f;
    }

    // ray march into the hdr texture, the disk reads the dye of the newest fluid state
    Use({ { &m_q[m_qCur], kSrv } });
    runPass(m_psoTrace.Get(), kBlockTrace + m_qCur, fullSize, fullSize);
    transition({ m_hdr.Get() }, kUav, kSrv);

    // shrink the hdr image step by step, the first step also cuts away everything below the threshold
    for (UINT k = 0; k < kBloomLevels; ++k) {
        glm::uvec2 src = (k == 0) ? fullSize : LevelSize(k - 1);
        runPass(k == 0 ? m_psoDownFirst.Get() : m_psoDown.Get(), kBlockDown + k, LevelSize(k), src);
        transition({ m_bloomDown[k].Get() }, kUav, kSrv);
    }

    // grow back up from the smallest level, mixing each level with the one before it
    for (UINT k = last; k-- > 0; ) {
        runPass(m_psoUp.Get(), kBlockUp + k, LevelSize(k), LevelSize(k + 1));
        transition({ m_bloomUp[k].Get() }, kUav, kSrv);
    }

    // add the bloom to the hdr image, tonemap, write ldr
    runPass(m_psoTonemap.Get(), kBlockTonemap, fullSize, fullSize);

    // put every texture back in the uav state for the next frame, get ready to copy ldr to the backbuffer
    std::vector<D3D12_RESOURCE_BARRIER> toCopy;
    toCopy.push_back(CD3DX12_RESOURCE_BARRIER::Transition(m_hdr.Get(), kSrv, kUav));
    for (auto& r : m_bloomDown)
        toCopy.push_back(CD3DX12_RESOURCE_BARRIER::Transition(r.Get(), kSrv, kUav));
    for (auto& r : m_bloomUp)
        toCopy.push_back(CD3DX12_RESOURCE_BARRIER::Transition(r.Get(), kSrv, kUav));
    toCopy.push_back(CD3DX12_RESOURCE_BARRIER::Transition(m_ldr.Get(),
        kUav, D3D12_RESOURCE_STATE_COPY_SOURCE));
    toCopy.push_back(CD3DX12_RESOURCE_BARRIER::Transition(bb,
        D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST));
    m_cmdList->ResourceBarrier((UINT)toCopy.size(), toCopy.data());
    m_cmdList->CopyResource(bb, m_ldr.Get());

    D3D12_RESOURCE_BARRIER back[2] = {
        CD3DX12_RESOURCE_BARRIER::Transition(m_ldr.Get(),
            D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        CD3DX12_RESOURCE_BARRIER::Transition(bb,
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT),
    };
    m_cmdList->ResourceBarrier(2, back);

    HR(m_cmdList->Close());
    ID3D12CommandList* lists[] = { m_cmdList.Get() };
    m_queue->ExecuteCommandLists(1, lists);

    const UINT syncInterval = m_vsync ? 1 : 0;
    const UINT presentFlags = (!m_vsync && m_tearingSupported) ? DXGI_PRESENT_ALLOW_TEARING : 0;
    HRESULT presentResult = m_swapchain->Present(syncInterval, presentFlags);
    if (presentResult == DXGI_ERROR_DEVICE_REMOVED || presentResult == DXGI_ERROR_DEVICE_RESET)
        SDL_Log("device removed, reason: 0x%08X", (unsigned)m_device->GetDeviceRemovedReason());
    HR(presentResult);

    m_frameFenceValues[m_frameIndex] = ++m_fenceValue;
    HR(m_queue->Signal(m_fence.Get(), m_fenceValue));

    m_frameIndex = m_swapchain->GetCurrentBackBufferIndex();
}

void Renderer::Shutdown()
{
    if (m_fence && m_queue) Flush();
    if (m_fenceEvent) {
        CloseHandle(m_fenceEvent);
        m_fenceEvent = nullptr;
    }
}
