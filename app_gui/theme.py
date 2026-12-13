"""Единые шрифты и оформление для обеих вкладок приложения."""

import tkinter as tk
from tkinter import font, ttk
from matplotlib import rcParams
from matplotlib.text import Text


def _font_size(root: tk.Misc, line_height: int) -> int:
    """Подбирает размер по реальной метрике шрифта, включая системный DPI."""
    probe = font.Font(root=root, family="sans-serif", size=-13)
    return -max(1, round(13 * line_height / probe.metrics("linespace")))


def set_font_size(widget: tk.Misc, size: int) -> None:
    """Меняет размер текста обеих вкладок; size — размер подписей графика в пунктах."""
    if not 8 <= size <= 24:
        raise ValueError("Размер шрифта должен быть от 8 до 24")
    root = widget.winfo_toplevel()
    root.font_size = size
    body = _font_size(root, 22 * size / 12)
    small = _font_size(root, 20 * size / 12)
    title = _font_size(root, 28 * size / 12)
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont', 'TkFixedFont'):
        font.nametofont(name, root=root).configure(size=body)
    style = ttk.Style(root)
    style.configure('TLabelframe.Label', font=('sans-serif', body, 'bold'))
    style.configure('Title.TLabel', font=('sans-serif', title, 'bold'))
    style.configure('Muted.TLabel', foreground='#64748b', font=('sans-serif', small))
    style.configure('Treeview', rowheight=round(28 * size / 12))
    style.configure('Treeview.Heading', font=('sans-serif', small, 'bold'), padding=(4, 5))
    rcParams.update({"font.size": size, "axes.labelsize": size,
                     "xtick.labelsize": size, "ytick.labelsize": size})


def resize_plot_fonts(widget, figure):
    for text in figure.findobj(Text):
        text.set_fontsize(widget.winfo_toplevel().font_size)


def configure_theme(widget: tk.Misc) -> None:
    root = widget.winfo_toplevel()
    if getattr(root, '_fuzzy_theme_configured', False):
        return
    root._fuzzy_theme_configured = True
    style = ttk.Style(root)
    style.theme_use('clam')
    background = '#f4f6fa'
    foreground = '#1e293b'
    root.configure(background=background)
    root.option_add('*Text.Font', 'TkTextFont')
    style.configure('.', background=background, foreground=foreground, font='TkDefaultFont')
    style.configure('TButton', padding=(10, 4))
    style.configure('TEntry', fieldbackground='white', padding=4)
    style.configure('TCombobox', fieldbackground='white', padding=4)
    style.map('TCombobox', fieldbackground=[('readonly', 'white')])
    style.configure('TSpinbox', fieldbackground='white', padding=4)
    style.configure('TLabelframe', bordercolor='#d9e0eb', relief='solid')
    style.configure('Accent.TButton', background='#2563eb', foreground='white')
    style.map('Accent.TButton', background=[('active', '#1d4ed8'), ('disabled', '#cbd5e1')])
    style.configure('Treeview', background='white', fieldbackground='white')
    style.configure('TNotebook.Tab', padding=(12, 6))
    set_font_size(root, 12)
