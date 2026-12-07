#include "upscaler/overlay_window.h"

namespace xeniphs {

OverlayWindow::~OverlayWindow() {
    Destroy();
}

LRESULT CALLBACK OverlayWindow::WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (msg == WM_NCHITTEST) {
        return HTTRANSPARENT;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

bool OverlayWindow::Create(HWND targetHwnd) {
    Destroy();

    HMONITOR mon = MonitorFromWindow(targetHwnd ? targetHwnd : GetDesktopWindow(), MONITOR_DEFAULTTONEAREST);
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(mon, &mi)) {
        monitorRect_ = RECT{0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)};
    } else {
        monitorRect_ = mi.rcMonitor;
    }

    width_ = static_cast<uint32_t>(std::max<LONG>(1, monitorRect_.right - monitorRect_.left));
    height_ = static_cast<uint32_t>(std::max<LONG>(1, monitorRect_.bottom - monitorRect_.top));

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = &OverlayWindow::WndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"XeniphsOverlayWindowClass";
    classAtom_ = RegisterClassExW(&wc);
    if (!classAtom_ && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
        return false;
    }

    const DWORD exStyle = WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED |
                          WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_NOREDIRECTIONBITMAP;
    hwnd_ = CreateWindowExW(
        exStyle,
        L"XeniphsOverlayWindowClass",
        L"XeniphsOverlay",
        WS_POPUP,
        monitorRect_.left,
        monitorRect_.top,
        static_cast<int>(width_),
        static_cast<int>(height_),
        nullptr,
        nullptr,
        GetModuleHandleW(nullptr),
        nullptr);
    if (!hwnd_) return false;

    if (!SetWindowDisplayAffinity(hwnd_, WDA_EXCLUDEFROMCAPTURE)) {
        Destroy();
        return false;
    }

    SetWindowPos(hwnd_, HWND_TOPMOST, monitorRect_.left, monitorRect_.top,
        static_cast<int>(width_), static_cast<int>(height_),
        SWP_NOACTIVATE | SWP_SHOWWINDOW);
    return true;
}

void OverlayWindow::Destroy() {
    if (cursorClipped_) {
        ReleaseCursorClip();
        cursorClipped_ = false;
    }
    if (hwnd_) {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
}

void OverlayWindow::UpdateCursorClip(bool enableClip, HWND targetHwnd) {
    if (!enableClip || !targetHwnd || !IsWindow(targetHwnd) || GetForegroundWindow() != targetHwnd) {
        if (cursorClipped_) {
            ReleaseCursorClip();
            cursorClipped_ = false;
        }
        return;
    }

    // Even when OS cursor is hidden (custom in-game pointer like Roblox), confine pointer to target client
    // bounds while foreground so clicks never leak outside the scaled viewport, without drawing a second cursor.
    RECT client{};
    if (!GetClientRect(targetHwnd, &client)) return;
    POINT tl{client.left, client.top};
    POINT br{client.right, client.bottom};
    ClientToScreen(targetHwnd, &tl);
    ClientToScreen(targetHwnd, &br);
    RECT clipRect{tl.x, tl.y, br.x, br.y};
    if (clipRect.right > clipRect.left && clipRect.bottom > clipRect.top) {
        if (ClipCursor(&clipRect)) {
            cursorClipped_ = true;
        }
    }
}

void OverlayWindow::ReleaseCursorClip() {
    ClipCursor(nullptr);
}

void OverlayWindow::PumpMessages() {
    MSG msg{};
    while (PeekMessageW(&msg, hwnd_, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

} // namespace xeniphs
