const demo = document.querySelector("#observation-demo");
const links = document.querySelectorAll("[data-demo]");

for (const link of links) {
  link.addEventListener("click", (event) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (link.getAttribute("aria-current") === "true") return;
    for (const item of links) item.removeAttribute("aria-current");
    link.setAttribute("aria-current", "true");
    demo.src = link.href;
  });
}

let demoSize;
demo.addEventListener("load", () => {
  demoSize?.disconnect();
  const content = demo.contentDocument?.querySelector("main");
  if (!content) return;
  const fit = () => {
    const height = Math.ceil(content.getBoundingClientRect().height) + 2;
    if (height > 2 && demo.style.height !== height + "px") demo.style.height = height + "px";
  };
  demoSize = new ResizeObserver(fit);
  demoSize.observe(content);
  fit();
});
