import type { VlmModelEntry } from '../vlm/config';

export interface ModelPickerOptions {
  // Placeholder shown when input is empty (e.g. "Default (gpt-5.4)").
  placeholder?: string;
  // When true, shows a top option to clear override and follow the default model.
  allowClear?: boolean;
  clearLabel?: () => string;
  getModels: () => VlmModelEntry[];
  onEnsureModels?: () => void;
  onSelect?: (modelId: string) => void;
  onCommit?: (modelId: string) => void;
  emptyText?: () => string;
}

// Restrained monochrome combobox matching Ymir's task-picker aesthetic:
// - Opening always shows ALL available models (highlighting the current selection).
// - Filtering activates only once the user starts typing.
// - Supports keyboard navigation (ArrowUp/ArrowDown/Enter/Escape) and free-text model IDs.
export class ModelPicker {
  readonly root: HTMLDivElement;
  readonly input: HTMLInputElement;
  private readonly toggleBtn: HTMLButtonElement;
  private readonly menu: HTMLDivElement;
  private openState = false;
  private filtering = false;
  private activeIdx = -1;
  private renderedItems: { value: string; isClear?: boolean }[] = [];
  private currentValue = '';
  private committedValue = '';

  constructor(
    container: HTMLElement,
    private readonly opts: ModelPickerOptions,
    inputId?: string,
  ) {
    this.root = document.createElement('div');
    this.root.className = 'mp-root';

    this.input = document.createElement('input');
    this.input.type = 'text';
    this.input.className = 'mp-input';
    this.input.autocomplete = 'off';
    this.input.spellcheck = false;
    this.input.setAttribute('role', 'combobox');
    this.input.setAttribute('aria-autocomplete', 'list');
    this.input.setAttribute('aria-expanded', 'false');
    if (inputId) this.input.id = inputId;
    if (opts.placeholder) this.input.placeholder = opts.placeholder;

    this.toggleBtn = document.createElement('button');
    this.toggleBtn.type = 'button';
    this.toggleBtn.className = 'mp-chevron';
    this.toggleBtn.tabIndex = -1;
    this.toggleBtn.setAttribute('aria-hidden', 'true');
    this.toggleBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="m6.5 9.5 5.5 5.5 5.5-5.5" /></svg>';

    this.menu = document.createElement('div');
    this.menu.className = 'mp-menu';
    this.menu.setAttribute('role', 'listbox');
    this.menu.hidden = true;

    this.root.append(this.input, this.toggleBtn);
    container.replaceChildren(this.root);
    document.body.append(this.menu);

    this.bind();
  }

  get value(): string {
    return this.input.value.trim();
  }

  set value(next: string) {
    this.currentValue = next;
    this.committedValue = next;
    this.input.value = next;
    if (this.openState && !this.filtering) this.renderMenu();
  }

  setPlaceholder(text: string) {
    this.input.placeholder = text;
  }

  refresh() {
    if (this.openState) this.renderMenu();
  }

  open() {
    if (this.openState) {
      this.positionMenu();
      return;
    }
    this.openState = true;
    this.filtering = false;
    this.menu.hidden = false;
    this.input.setAttribute('aria-expanded', 'true');
    this.opts.onEnsureModels?.();
    this.renderMenu();
    this.positionMenu();
  }

  close(commitText = false) {
    if (!this.openState) return;
    this.openState = false;
    this.filtering = false;
    this.activeIdx = -1;
    this.menu.hidden = true;
    this.input.setAttribute('aria-expanded', 'false');
    if (commitText) {
      const next = this.input.value.trim();
      if (next !== this.committedValue) {
        this.committedValue = next;
        this.currentValue = next;
        this.opts.onCommit?.(next);
      }
    }
  }

  private positionMenu() {
    const rect = this.root.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom - 12;
    const spaceAbove = rect.top - 12;
    const width = Math.max(rect.width, 220);
    const left = Math.min(rect.left, window.innerWidth - width - 10);
    this.menu.style.left = `${Math.max(8, left)}px`;
    this.menu.style.width = `${width}px`;

    const maxH = Math.min(260, Math.max(120, spaceBelow >= 160 || spaceBelow >= spaceAbove ? spaceBelow : spaceAbove));
    this.menu.style.maxHeight = `${maxH}px`;
    if (spaceBelow >= 160 || spaceBelow >= spaceAbove) {
      this.menu.style.top = `${rect.bottom + 4}px`;
      this.menu.style.bottom = '';
    } else {
      this.menu.style.top = '';
      this.menu.style.bottom = `${window.innerHeight - rect.top + 4}px`;
    }
  }

  private renderMenu() {
    const models = this.opts.getModels();
    const query = this.filtering ? this.input.value.trim().toLowerCase() : '';
    const filtered = query
      ? models.filter(
          (m) => m.id.toLowerCase().includes(query) || (m.name && m.name.toLowerCase().includes(query)),
        )
      : models;

    this.renderedItems = [];
    const nodes: HTMLElement[] = [];

    if (this.opts.allowClear && (!query || (this.opts.clearLabel?.() ?? '').toLowerCase().includes(query))) {
      const idx = this.renderedItems.length;
      this.renderedItems.push({ value: '', isClear: true });
      const selected = !this.currentValue;
      nodes.push(this.makeOption(idx, this.opts.clearLabel?.() ?? 'Default', undefined, selected, true));
    }

    for (const m of filtered) {
      const idx = this.renderedItems.length;
      this.renderedItems.push({ value: m.id });
      const selected = this.currentValue === m.id;
      const sub = m.name && m.name !== m.id ? m.name : undefined;
      nodes.push(this.makeOption(idx, m.id, sub, selected, false));
    }

    if (nodes.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'mp-empty';
      empty.textContent = this.opts.emptyText?.() ?? (query ? 'No matching models' : 'No models loaded');
      this.menu.replaceChildren(empty);
      this.activeIdx = -1;
      return;
    }

    if (this.activeIdx >= this.renderedItems.length) this.activeIdx = this.renderedItems.length - 1;
    if (this.activeIdx < 0) {
      const selIdx = this.renderedItems.findIndex((item) => item.value === this.currentValue);
      this.activeIdx = selIdx >= 0 ? selIdx : 0;
    }
    this.menu.replaceChildren(...nodes);
    this.syncActiveClass(true);
  }

  private makeOption(
    idx: number,
    title: string,
    subtitle: string | undefined,
    selected: boolean,
    isClear: boolean,
  ): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = isClear ? 'mp-option mp-option-clear' : 'mp-option';
    btn.setAttribute('role', 'option');
    btn.setAttribute('aria-selected', String(selected));
    btn.dataset.idx = String(idx);

    const textWrap = document.createElement('span');
    textWrap.className = 'mp-option-text';
    const main = document.createElement('span');
    main.className = 'mp-option-id';
    main.textContent = title;
    textWrap.append(main);
    if (subtitle) {
      const sub = document.createElement('span');
      sub.className = 'mp-option-sub';
      sub.textContent = subtitle;
      textWrap.append(sub);
    }
    btn.append(textWrap);

    if (selected) {
      const check = document.createElement('span');
      check.className = 'mp-check';
      check.setAttribute('aria-hidden', 'true');
      check.innerHTML = '<svg viewBox="0 0 24 24"><path d="m5 12.5 4.5 4.5L19 7.5" /></svg>';
      btn.append(check);
    }

    btn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      this.choose(idx);
    });
    btn.addEventListener('pointerenter', () => {
      this.activeIdx = idx;
      this.syncActiveClass(false);
    });
    return btn;
  }

  private syncActiveClass(scrollIntoView: boolean) {
    const opts = this.menu.querySelectorAll<HTMLButtonElement>('.mp-option');
    opts.forEach((btn, i) => {
      const active = i === this.activeIdx;
      btn.classList.toggle('active', active);
      if (active && scrollIntoView) btn.scrollIntoView({ block: 'nearest' });
    });
  }

  private choose(idx: number) {
    const item = this.renderedItems[idx];
    if (!item) return;
    this.currentValue = item.value;
    this.committedValue = item.value;
    this.input.value = item.value;
    this.close(false);
    this.opts.onSelect?.(item.value);
    this.opts.onCommit?.(item.value);
  }

  private bind() {
    this.input.addEventListener('focus', () => this.open());
    this.input.addEventListener('click', () => this.open());
    this.toggleBtn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      if (this.openState) {
        this.close(true);
      } else {
        this.input.focus();
        this.open();
      }
    });
    this.input.addEventListener('input', () => {
      this.filtering = true;
      this.activeIdx = 0;
      if (!this.openState) this.open();
      else this.renderMenu();
    });
    this.input.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        if (!this.openState) this.open();
        else if (this.renderedItems.length > 0) {
          this.activeIdx = (this.activeIdx + 1) % this.renderedItems.length;
          this.syncActiveClass(true);
        }
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        if (!this.openState) this.open();
        else if (this.renderedItems.length > 0) {
          this.activeIdx = (this.activeIdx - 1 + this.renderedItems.length) % this.renderedItems.length;
          this.syncActiveClass(true);
        }
      } else if (e.key === 'Enter') {
        if (this.openState && this.activeIdx >= 0 && this.renderedItems[this.activeIdx]) {
          // If the user typed a custom model not in the list, keep their typed text.
          const typed = this.input.value.trim();
          const item = this.renderedItems[this.activeIdx];
          if (this.filtering && typed && !this.renderedItems.some((x) => x.value === typed) && this.renderedItems.length === 0) {
            this.close(true);
          } else {
            e.preventDefault();
            this.choose(this.activeIdx);
          }
        } else {
          this.close(true);
        }
      } else if (e.key === 'Escape') {
        if (this.openState) {
          e.preventDefault();
          e.stopPropagation();
          this.input.value = this.committedValue;
          this.currentValue = this.committedValue;
          this.close(false);
        }
      }
    });
    this.input.addEventListener('blur', () => {
      this.close(true);
    });
    const reposition = () => {
      if (this.openState) this.positionMenu();
    };
    window.addEventListener('resize', reposition);
    window.addEventListener('scroll', reposition, true);
  }
}
