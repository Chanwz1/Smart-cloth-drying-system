const sidebar = '[data-testid="stSidebar"]';
const closeButton = `${sidebar} [data-testid="stSidebarCollapseButton"] button`;
const openButton = '[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button';
const navLink = `${sidebar} [data-testid="stSidebarNavLink"]`;

export default function () {
    function labelControls() {
        const open = document.querySelector(openButton);
        const close = document.querySelector(closeButton);
        if (open) open.setAttribute("aria-label", "Open navigation");
        if (close) close.setAttribute("aria-label", "Close navigation");
        document.querySelectorAll(navLink).forEach(link => {
            const text = link.querySelector("p")?.textContent.trim();
            if (text) link.setAttribute("aria-label", text);
        });
    }

    function closeDrawer() {
        if (document.querySelector(sidebar)?.getAttribute("aria-expanded") !== "true") return;
        document.querySelector(closeButton)?.click();
    }

    function onSelect(event) {
        if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        if (event.target.closest?.(navLink)) requestAnimationFrame(closeDrawer);
    }

    function onEscape(event) {
        if (event.key === "Escape" && event.target.closest?.(sidebar)) closeDrawer();
    }

    // The native expand/collapse controls can be remounted when the drawer changes.
    const observer = new MutationObserver(labelControls);
    observer.observe(document.querySelector('[data-testid="stApp"]') ?? document.body, { childList: true, subtree: true });
    labelControls();
    document.addEventListener("click", onSelect, true);
    document.addEventListener("keydown", onEscape);
    return () => {
        observer.disconnect();
        document.removeEventListener("click", onSelect, true);
        document.removeEventListener("keydown", onEscape);
    };
}
