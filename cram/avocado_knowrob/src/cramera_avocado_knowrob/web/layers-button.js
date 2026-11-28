/**
 * The Layers menu as a button in the playback footer (user request 2026-11-28): the viewer draws the Layers menu
 * (#layers) as an overlay at the top left of the 3D view, over the scene. Here it is hidden, and a "Layers" button
 * in the control frame (footer#timeline, next to Play / Record video / Save this run) opens it as a pop-up just
 * above the footer. Done from this plugin so the cramera checkout stays unchanged; it applies to every scene of
 * a viewer that has the plugin. The button re-inserts itself when the footer re-renders (scene change, live run).
 */

const STYLE = `
#layers.akr-layers { top: auto; bottom: 10px; left: 10px; max-height: min(60vh, calc(100% - 20px)); }
#layers.akr-layers:not(.akr-open) { display: none; }
#layers.akr-layers .layers-title button { display: none; }      /* the fold arrow: the footer button opens and closes */
.akr-layers-button { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.akr-layers-button[aria-expanded="true"] { border-color: var(--accent); color: var(--accent); }
`;

export function layersInFooter(document) {
  const layers = document.getElementById('layers');
  const footer = document.getElementById('timeline');
  if (!layers || !footer) return;
  const style = document.createElement('style');
  style.textContent = STYLE;
  document.head.append(style);
  layers.classList.add('akr-layers');
  layers.classList.remove('folded');          // the menu's own folded state would hide it once opened

  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'akr-layers-button';
  button.textContent = '☰ Layers';
  button.title = 'Show or hide the layers: objects, frames, markers, labels, shadow, follow robot, cinematic camera, per-object visibility';
  button.setAttribute('aria-controls', 'layers');
  button.setAttribute('aria-expanded', 'false');
  const setOpen = (open) => {
    layers.classList.toggle('akr-open', open);
    if (open) layers.classList.remove('folded');
    button.setAttribute('aria-expanded', String(open));
  };
  button.addEventListener('click', (e) => { e.stopPropagation(); setOpen(!layers.classList.contains('akr-open')); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setOpen(false); });
  document.addEventListener('pointerdown', (e) => {
    if (layers.classList.contains('akr-open') && !layers.contains(e.target) && e.target !== button) setOpen(false);
  });

  const place = () => {
    // next to the footer's own buttons, in their style (Play, Record video; Save this run in a live run)
    const row = footer.querySelector('.workflow-buttons') ?? footer.firstElementChild ?? footer;
    const sibling = [...row.querySelectorAll('button')].find((b) => b !== button);
    if (sibling) button.className = `${sibling.className.replace(/\b(primary|record\S*|play\S*|save\S*)\b/g, '').trim()} akr-layers-button`;
    if (button.parentElement !== row) row.append(button);
  };
  place();
  new MutationObserver(() => { if (!footer.contains(button)) place(); }).observe(footer, { childList: true, subtree: true });
}
