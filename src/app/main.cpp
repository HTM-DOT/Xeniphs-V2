#include "common/types.h"
#include "common/gpu_selector.h"
#include "upscaler/upscale_session.h"
#include "app/live_tuner_window.h"

#include <commctrl.h>
#include <winrt/Windows.Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace xeniphs;

namespace {

constexpr int IDC_GPU_COMBO     = 1001;
constexpr int IDC_DELAY_COMBO   = 1002;
constexpr int IDC_SHARP_SLIDER  = 1003;
constexpr int IDC_SHARP_VALUE   = 1004;
constexpr int IDC_ASPECT_CHK    = 1005;
constexpr int IDC_CURSOR_CHK    = 1006;
constexpr int IDC_HUD_CHK       = 1007;
constexpr int IDC_START_STOP    = 1008;
constexpr int IDC_STATUS_TEXT   = 1009;
constexpr int IDC_PRESET_COMBO  = 1010;
constexpr int IDC_AA_COMBO      = 1011;
constexpr int IDC_LIVE_TUNER    = 1012;

constexpr int HOTKEY_START_STOP = 1;
constexpr int HOTKEY_TOGGLE_HUD = 2;
constexpr int HOTKEY_LIVE_TUNER = 3;
constexpr int HOTKEY_BYPASS     = 4;
constexpr int HOTKEY_SPLIT      = 5;

constexpr UINT_PTR TIMER_COUNTDOWN = 1;
constexpr UINT_PTR TIMER_TELEMETRY = 2;

struct AppState {
    HWND mainHwnd = nullptr;
    HWND gpuCombo = nullptr;
    HWND presetCombo = nullptr;
    HWND aaCombo = nullptr;
    HWND delayCombo = nullptr;
    HWND sharpSlider = nullptr;
    HWND sharpLabel = nullptr;
    HWND aspectChk = nullptr;
    HWND cursorChk = nullptr;
    HWND hudChk = nullptr;
    HWND startBtn = nullptr;
    HWND tunerBtn = nullptr;
    HWND statusLabel = nullptr;
    HFONT uiFont = nullptr;

    std::vector<AdapterInfo> adapters;
    UpscalerConfig config{};
    UpscaleSession session;
    LiveTunerWindow tunerWindow;

    bool countingDown = false;
    int countdownRemaining = 0;
    UINT dpi = 96;
};

int ScaleDpi(const AppState& s, int px) {
    return MulDiv(px, static_cast<int>(s.dpi), 96);
}

UpscalerConfig ReadConfigFromUi(const AppState& s) {
    UpscalerConfig cfg = s.config;
    int gpuIdx = static_cast<int>(SendMessageW(s.gpuCombo, CB_GETCURSEL, 0, 0));
    if (gpuIdx <= 0) {
        cfg.gpuMode = GpuPreferenceMode::Auto;
    } else if (gpuIdx - 1 < static_cast<int>(s.adapters.size())) {
        cfg.gpuMode = GpuPreferenceMode::ExplicitLuid;
        cfg.explicitLuid = s.adapters[static_cast<size_t>(gpuIdx - 1)].luid;
    }

    int presetIdx = static_cast<int>(SendMessageW(s.presetCombo, CB_GETCURSEL, 0, 0));
    cfg.preset = (presetIdx == 1) ? UpscalePreset::FastEasu : UpscalePreset::GameDetailCnn;

    int aaIdx = static_cast<int>(SendMessageW(s.aaCombo, CB_GETCURSEL, 0, 0));
    cfg.aaMode = (aaIdx == 2) ? AntiAliasingMode::Off
               : ((aaIdx == 1) ? AntiAliasingMode::SmaaFast : AntiAliasingMode::SmaaUltraSafe);

    int delayIdx = static_cast<int>(SendMessageW(s.delayCombo, CB_GETCURSEL, 0, 0));
    cfg.scaleDelaySeconds = (delayIdx == 1) ? 3u : ((delayIdx == 2) ? 5u : 0u);

    int pos = static_cast<int>(SendMessageW(s.sharpSlider, TBM_GETPOS, 0, 0));
    cfg.sharpness = std::clamp(static_cast<float>(pos) / 100.0f, 0.0f, 1.0f);
    cfg.aspectRatioLock = (SendMessageW(s.aspectChk, BM_GETCHECK, 0, 0) == BST_CHECKED);
    cfg.cursorScalingClip = (SendMessageW(s.cursorChk, BM_GETCHECK, 0, 0) == BST_CHECKED);
    cfg.showHud = (SendMessageW(s.hudChk, BM_GETCHECK, 0, 0) == BST_CHECKED);
    return cfg;
}

void UpdateSharpnessLabel(AppState& s) {
    int pos = static_cast<int>(SendMessageW(s.sharpSlider, TBM_GETPOS, 0, 0));
    wchar_t buf[32]{};
    std::swprintf(buf, 32, L"%.2f", static_cast<double>(pos) / 100.0);
    SetWindowTextW(s.sharpLabel, buf);
}

void SyncMainUiFromConfig(AppState& s) {
    SendMessageW(s.presetCombo, CB_SETCURSEL, (s.config.preset == UpscalePreset::FastEasu) ? 1 : 0, 0);
    int aaSel = (s.config.aaMode == AntiAliasingMode::Off) ? 2
              : ((s.config.aaMode == AntiAliasingMode::SmaaFast) ? 1 : 0);
    SendMessageW(s.aaCombo, CB_SETCURSEL, aaSel, 0);
    int sharpPos = std::clamp(static_cast<int>(std::lround(s.config.sharpness * 100.0f)), 0, 100);
    SendMessageW(s.sharpSlider, TBM_SETPOS, TRUE, sharpPos);
    UpdateSharpnessLabel(s);
}

void SetStatusText(AppState& s, const std::wstring& txt) {
    SetWindowTextW(s.statusLabel, txt.c_str());
}

void UpdateButtonsAndStatus(AppState& s) {
    if (s.countingDown) {
        wchar_t btn[64]{};
        std::swprintf(btn, 64, L"Cancel (%d s)", s.countdownRemaining);
        SetWindowTextW(s.startBtn, btn);
        wchar_t st[128]{};
        std::swprintf(st, 128, L"Focus target window... starting in %d s", s.countdownRemaining);
        SetStatusText(s, st);
    } else if (s.session.IsActive()) {
        SetWindowTextW(s.startBtn, L"Stop Scaling (Ctrl+Alt+S)");
        LiveTelemetry t = s.session.GetTelemetry();
        wchar_t st[256]{};
        std::swprintf(st, 256, L"Active: %s (%s) | %.1f FPS | GPU %.2f ms | p99 %.2f ms",
            Utf8ToWide(t.adapterName).c_str(),
            t.fp16Active ? L"FP16" : L"FP32",
            t.fps, t.gpuMs, t.p99FrameMs);
        SetStatusText(s, st);
        s.tunerWindow.UpdateTelemetry(t, true);
    } else {
        SetWindowTextW(s.startBtn, L"Start Scaling (Ctrl+Alt+S)");
        LiveTelemetry t = s.session.GetTelemetry();
        s.tunerWindow.UpdateTelemetry(t, false);
        if (!t.lastError.empty()) {
            SetStatusText(s, L"Stopped: " + Utf8ToWide(t.lastError));
        } else {
            SetStatusText(s, L"Idle | Ctrl+Alt+S Start | T Tuner | B Bypass | V Split | H HUD");
        }
    }
}

void StopScalingOrCountdown(AppState& s) {
    if (s.countingDown) {
        KillTimer(s.mainHwnd, TIMER_COUNTDOWN);
        s.countingDown = false;
        s.countdownRemaining = 0;
    }
    if (s.session.IsActive()) {
        KillTimer(s.mainHwnd, TIMER_TELEMETRY);
        s.session.Stop();
    }
    UpdateButtonsAndStatus(s);
}

void BeginScalingOnWindow(AppState& s, HWND target) {
    if (!target || !IsWindow(target) || target == s.mainHwnd || target == GetShellWindow() || target == GetDesktopWindow()) {
        SetStatusText(s, L"No valid foreground target window (focus target app and press Ctrl+Alt+S)");
        return;
    }
    s.config = ReadConfigFromUi(s);
    if (s.session.Start(target, s.config, s.mainHwnd)) {
        SetTimer(s.mainHwnd, TIMER_TELEMETRY, 250, nullptr);
    }
    UpdateButtonsAndStatus(s);
}

void TriggerStartOrStop(AppState& s, bool fromHotkey) {
    if (s.session.IsActive() || s.countingDown) {
        StopScalingOrCountdown(s);
        return;
    }

    s.config = ReadConfigFromUi(s);
    if (fromHotkey || s.config.scaleDelaySeconds == 0) {
        BeginScalingOnWindow(s, GetForegroundWindow());
        return;
    }

    s.countingDown = true;
    s.countdownRemaining = static_cast<int>(s.config.scaleDelaySeconds);
    SetTimer(s.mainHwnd, TIMER_COUNTDOWN, 1000, nullptr);
    UpdateButtonsAndStatus(s);
}

void CreateChildControls(AppState& s, HWND hwnd) {
    s.dpi = GetDpiForWindow(hwnd);
    LOGFONTW lf{};
    lf.lfHeight = -ScaleDpi(s, 14);
    lf.lfWeight = FW_NORMAL;
    wcscpy_s(lf.lfFaceName, L"Segoe UI");
    s.uiFont = CreateFontIndirectW(&lf);

    auto makeCtrl = [&](const wchar_t* cls, const wchar_t* text, DWORD style, int x, int y, int w, int h, int id) -> HWND {
        HWND ch = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style,
            ScaleDpi(s, x), ScaleDpi(s, y), ScaleDpi(s, w), ScaleDpi(s, h),
            hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), GetModuleHandleW(nullptr), nullptr);
        if (s.uiFont) SendMessageW(ch, WM_SETFONT, reinterpret_cast<WPARAM>(s.uiFont), TRUE);
        return ch;
    };

    makeCtrl(L"STATIC", L"GPU Adapter:", 0, 16, 18, 120, 22, 0);
    s.gpuCombo = makeCtrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 144, 14, 260, 200, IDC_GPU_COMBO);
    SendMessageW(s.gpuCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Auto (Intel Iris Xe Offload)"));
    s.adapters = EnumerateHardwareAdapters();
    for (const auto& a : s.adapters) {
        std::wstring label = a.description + (a.isIntegrated ? L" [iGPU]" : (a.isDiscrete ? L" [dGPU]" : L""));
        SendMessageW(s.gpuCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
    }
    SendMessageW(s.gpuCombo, CB_SETCURSEL, 0, 0);

    makeCtrl(L"STATIC", L"Upscale Preset:", 0, 16, 52, 120, 22, 0);
    s.presetCombo = makeCtrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 144, 48, 260, 140, IDC_PRESET_COMBO);
    SendMessageW(s.presetCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Game Detail (CNN FP16)"));
    SendMessageW(s.presetCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Fast (EASU + RCAS)"));
    SendMessageW(s.presetCombo, CB_SETCURSEL, 0, 0);

    makeCtrl(L"STATIC", L"Anti-Aliasing:", 0, 16, 86, 120, 22, 0);
    s.aaCombo = makeCtrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 144, 82, 260, 160, IDC_AA_COMBO);
    SendMessageW(s.aaCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"SMAA Ultra-Safe (Default)"));
    SendMessageW(s.aaCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"SMAA Fast"));
    SendMessageW(s.aaCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Off"));
    SendMessageW(s.aaCombo, CB_SETCURSEL, 0, 0);

    makeCtrl(L"STATIC", L"Capture Delay:", 0, 16, 120, 120, 22, 0);
    s.delayCombo = makeCtrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 144, 116, 260, 140, IDC_DELAY_COMBO);
    SendMessageW(s.delayCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Immediate (0 s)"));
    SendMessageW(s.delayCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"3 seconds"));
    SendMessageW(s.delayCombo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"5 seconds"));
    SendMessageW(s.delayCombo, CB_SETCURSEL, 1, 0);

    makeCtrl(L"STATIC", L"RCAS Sharpness:", 0, 16, 158, 120, 22, 0);
    s.sharpSlider = makeCtrl(TRACKBAR_CLASSW, L"", TBS_HORZ | TBS_NOTICKS | WS_TABSTOP, 140, 154, 210, 28, IDC_SHARP_SLIDER);
    SendMessageW(s.sharpSlider, TBM_SETRANGE, TRUE, MAKELONG(0, 100));
    SendMessageW(s.sharpSlider, TBM_SETPOS, TRUE, 35);
    s.sharpLabel = makeCtrl(L"STATIC", L"0.35", SS_RIGHT, 356, 158, 48, 22, IDC_SHARP_VALUE);

    s.aspectChk = makeCtrl(L"BUTTON", L"Lock Aspect Ratio (1.5x 720p -> 1080p)", BS_AUTOCHECKBOX | WS_TABSTOP, 16, 194, 388, 24, IDC_ASPECT_CHK);
    SendMessageW(s.aspectChk, BM_SETCHECK, BST_CHECKED, 0);

    s.cursorChk = makeCtrl(L"BUTTON", L"Confine Cursor to Target Window (No WGC Duplicate)", BS_AUTOCHECKBOX | WS_TABSTOP, 16, 222, 388, 24, IDC_CURSOR_CHK);
    SendMessageW(s.cursorChk, BM_SETCHECK, BST_CHECKED, 0);

    s.hudChk = makeCtrl(L"BUTTON", L"Show Performance HUD (Ctrl+Alt+H)", BS_AUTOCHECKBOX | WS_TABSTOP, 16, 250, 388, 24, IDC_HUD_CHK);

    s.startBtn = makeCtrl(L"BUTTON", L"Start Scaling (Ctrl+Alt+S)", BS_DEFPUSHBUTTON | WS_TABSTOP, 16, 286, 232, 34, IDC_START_STOP);
    s.tunerBtn = makeCtrl(L"BUTTON", L"Live Tuner (Ctrl+Alt+T)", WS_TABSTOP, 256, 286, 148, 34, IDC_LIVE_TUNER);
    s.statusLabel = makeCtrl(L"STATIC", L"Idle", 0, 16, 332, 388, 42, IDC_STATUS_TEXT);

    UpdateSharpnessLabel(s);
    UpdateButtonsAndStatus(s);
}

LRESULT CALLBACK MainWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* state = reinterpret_cast<AppState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
    case WM_CREATE: {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
        state = reinterpret_cast<AppState*>(cs->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(state));
        state->mainHwnd = hwnd;
        CreateChildControls(*state, hwnd);
        state->config = ReadConfigFromUi(*state);
        state->tunerWindow.Create(GetModuleHandleW(nullptr), hwnd, state->config, [state](const UpscalerConfig& updated) {
            state->config.preset = updated.preset;
            state->config.aaMode = updated.aaMode;
            state->config.sharpness = updated.sharpness;
            state->config.tuning = updated.tuning;
            SyncMainUiFromConfig(*state);
            state->session.UpdateConfig(state->config);
        });
        RegisterHotKey(hwnd, HOTKEY_START_STOP, MOD_CONTROL | MOD_ALT, 'S');
        RegisterHotKey(hwnd, HOTKEY_TOGGLE_HUD, MOD_CONTROL | MOD_ALT, 'H');
        RegisterHotKey(hwnd, HOTKEY_LIVE_TUNER, MOD_CONTROL | MOD_ALT, 'T');
        RegisterHotKey(hwnd, HOTKEY_BYPASS,     MOD_CONTROL | MOD_ALT, 'B');
        RegisterHotKey(hwnd, HOTKEY_SPLIT,      MOD_CONTROL | MOD_ALT, 'V');
        return 0;
    }
    case WM_COMMAND: {
        if (!state) break;
        const int id = LOWORD(wParam);
        const int code = HIWORD(wParam);
        if (id == IDC_START_STOP) {
            TriggerStartOrStop(*state, false);
        } else if (id == IDC_LIVE_TUNER) {
            state->config = ReadConfigFromUi(*state);
            state->tunerWindow.SyncFromConfig(state->config);
            state->tunerWindow.ToggleVisible();
        } else if (id == IDC_ASPECT_CHK || id == IDC_CURSOR_CHK || id == IDC_HUD_CHK ||
                   ((id == IDC_PRESET_COMBO || id == IDC_AA_COMBO) && code == CBN_SELCHANGE)) {
            state->config = ReadConfigFromUi(*state);
            state->tunerWindow.SyncFromConfig(state->config);
            state->session.UpdateConfig(state->config);
        }
        return 0;
    }
    case WM_HSCROLL: {
        if (state && reinterpret_cast<HWND>(lParam) == state->sharpSlider) {
            UpdateSharpnessLabel(*state);
            state->config = ReadConfigFromUi(*state);
            state->tunerWindow.SyncFromConfig(state->config);
            state->session.UpdateConfig(state->config);
        }
        return 0;
    }
    case WM_HOTKEY: {
        if (!state) break;
        if (wParam == HOTKEY_START_STOP) {
            TriggerStartOrStop(*state, true);
        } else if (wParam == HOTKEY_TOGGLE_HUD) {
            const bool next = (SendMessageW(state->hudChk, BM_GETCHECK, 0, 0) != BST_CHECKED);
            SendMessageW(state->hudChk, BM_SETCHECK, next ? BST_CHECKED : BST_UNCHECKED, 0);
            state->config = ReadConfigFromUi(*state);
            state->session.UpdateConfig(state->config);
        } else if (wParam == HOTKEY_LIVE_TUNER) {
            state->config = ReadConfigFromUi(*state);
            state->tunerWindow.SyncFromConfig(state->config);
            state->tunerWindow.ToggleVisible();
        } else if (wParam == HOTKEY_BYPASS) {
            state->config.tuning.bypassUpscaler = !state->config.tuning.bypassUpscaler;
            state->tunerWindow.SyncFromConfig(state->config);
            state->session.UpdateConfig(state->config);
        } else if (wParam == HOTKEY_SPLIT) {
            uint32_t nextSplit = (static_cast<uint32_t>(state->config.tuning.splitMode) + 1u) % 3u;
            state->config.tuning.splitMode = static_cast<SplitCompareMode>(nextSplit);
            state->tunerWindow.SyncFromConfig(state->config);
            state->session.UpdateConfig(state->config);
        }
        return 0;
    }
    case WM_KEYDOWN: {
        if (state && wParam == VK_ESCAPE) {
            StopScalingOrCountdown(*state);
        }
        return 0;
    }
    case WM_TIMER: {
        if (!state) break;
        if (wParam == TIMER_COUNTDOWN) {
            --state->countdownRemaining;
            if (state->countdownRemaining <= 0) {
                KillTimer(hwnd, TIMER_COUNTDOWN);
                state->countingDown = false;
                BeginScalingOnWindow(*state, GetForegroundWindow());
            } else {
                UpdateButtonsAndStatus(*state);
            }
        } else if (wParam == TIMER_TELEMETRY) {
            UpdateButtonsAndStatus(*state);
        }
        return 0;
    }
    case UpscaleSession::WM_APP_SESSION_STOPPED: {
        if (state) {
            KillTimer(hwnd, TIMER_TELEMETRY);
            UpdateButtonsAndStatus(*state);
        }
        return 0;
    }
    case WM_CLOSE:
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY:
        if (state) {
            UnregisterHotKey(hwnd, HOTKEY_START_STOP);
            UnregisterHotKey(hwnd, HOTKEY_TOGGLE_HUD);
            UnregisterHotKey(hwnd, HOTKEY_LIVE_TUNER);
            UnregisterHotKey(hwnd, HOTKEY_BYPASS);
            UnregisterHotKey(hwnd, HOTKEY_SPLIT);
            StopScalingOrCountdown(*state);
            state->tunerWindow.Destroy();
            if (state->uiFont) {
                DeleteObject(state->uiFont);
                state->uiFont = nullptr;
            }
        }
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR cmdLine, int nCmdShow) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    winrt::init_apartment(winrt::apartment_type::single_threaded);

    INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_BAR_CLASSES};
    InitCommonControlsEx(&icc);

    const bool smokeTest = (cmdLine && std::wcsstr(cmdLine, L"--smoke-test") != nullptr);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = &MainWndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = L"XeniphsMainWindowClass";
    if (!RegisterClassExW(&wc)) return 1;

    AppState state{};
    UINT sysDpi = GetDpiForSystem();
    const int winW = MulDiv(432, static_cast<int>(sysDpi), 96);
    const int winH = MulDiv(424, static_cast<int>(sysDpi), 96);

    HWND hwnd = CreateWindowExW(
        0,
        L"XeniphsMainWindowClass",
        L"Xeniphs V2 - Global 1080p Dual-GPU Upscaler",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        CW_USEDEFAULT, CW_USEDEFAULT, winW, winH,
        nullptr, nullptr, hInst, &state);
    if (!hwnd) return 1;

    if (smokeTest) {
        if (state.adapters.size() < 2) {
            DestroyWindow(hwnd);
            return 2;
        }
        PostMessageW(hwnd, WM_CLOSE, 0, 0);
    } else {
        ShowWindow(hwnd, nCmdShow);
        UpdateWindow(hwnd);
    }

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (msg.message == WM_KEYDOWN && msg.wParam == VK_ESCAPE) {
            StopScalingOrCountdown(state);
        }
        if (!IsDialogMessageW(hwnd, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    return 0;
}
