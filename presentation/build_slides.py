"""Generate a crisp 16:9 publication-grade final presentation PDF from verified project outputs."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

if 'MPLCONFIGDIR' not in os.environ:
    os.environ['MPLCONFIGDIR'] = str(Path(tempfile.gettempdir()) / 'msf_slides_mpl')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / 'presentation' / 'final_sunum.pdf'
B6_DIR = ROOT / 'reports' / 'b6_figures'
S5_DIR = ROOT / 'reports' / 'stage5'

# Palette: modern academic navy, slate, warm amber, teal
NAVY = '#0F172A'
BLUE = '#1D4ED8'
SLATE = '#334155'
MUTED = '#64748B'
LIGHT_BG = '#F8FAFC'
CARD_BG = '#FFFFFF'
BORDER = '#CBD5E1'
AMBER = '#D97706'
TEAL = '#0F766E'
RED = '#B91C1C'

W_IN, H_IN = 13.333, 7.5
TOTAL_SLIDES = 12


def new_slide(dark: bool = False) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=180)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis('off')
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=NAVY if dark else LIGHT_BG, edgecolor='none', zorder=0))
    return fig, ax


def tr_upper(text: str) -> str:
    return text.replace('i', 'İ').replace('ı', 'I').upper()


def draw_header(ax: plt.Axes, section: str, title: str, slide_num: int) -> None:
    ax.add_patch(Rectangle((0.0, 0.875), 1.0, 0.125, facecolor=NAVY, edgecolor='none', zorder=1))
    ax.add_patch(Rectangle((0.0, 0.870), 1.0, 0.005, facecolor=AMBER, edgecolor='none', zorder=2))
    ax.text(0.035, 0.958, tr_upper(section), color='#93C5FD', fontsize=9.5, fontweight='bold', va='center', zorder=3)
    ax.text(0.035, 0.910, title, color='white', fontsize=17.0, fontweight='bold', va='center', zorder=3)
    # Footer
    ax.plot([0.035, 0.965], [0.042, 0.042], color='#E2E8F0', linewidth=0.9, zorder=1)
    ax.text(0.035, 0.022, 'Introduction to Data Science · Model Seçimi Kırılganlığı (UCI Beijing PM2.5, 2013–2017)',
            color=MUTED, fontsize=8.3, va='center', zorder=2)
    ax.text(0.965, 0.022, f'{slide_num} / {TOTAL_SLIDES}',
            color=SLATE, fontsize=8.8, fontweight='bold', ha='right', va='center', zorder=2)


def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str = '',
    body_lines: list[str] | None = None,
    accent: str = BLUE,
    bg: str = CARD_BG,
    title_size: float = 11.5,
    body_size: float = 9.8,
    line_step: float = 0.042,
) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle='round,pad=0.006,rounding_size=0.012',
        facecolor=bg, edgecolor=BORDER, linewidth=1.0, zorder=2,
    ))
    ax.add_patch(Rectangle((x, y + h - 0.007), w, 0.007, facecolor=accent, edgecolor='none', zorder=3))
    cur_y = y + h - 0.032
    if title:
        ax.text(x + 0.016, cur_y, title, color=NAVY, fontsize=title_size, fontweight='bold', va='top', zorder=4)
        cur_y -= 0.045
    if body_lines:
        for line in body_lines:
            ax.text(x + 0.016, cur_y, line, color=SLATE, fontsize=body_size, va='top', zorder=4)
            cur_y -= line_step


def place_image(fig: plt.Figure, img_path: Path, box: tuple[float, float, float, float]) -> None:
    """Place an image inside normalized figure box [left, bottom, width, height] preserving aspect ratio."""
    im = Image.open(img_path)
    iw, ih = im.size
    left, bottom, width, height = box
    box_w_in = width * W_IN
    box_h_in = height * H_IN
    scale = min(box_w_in / iw, box_h_in / ih)
    draw_w = (iw * scale) / W_IN
    draw_h = (ih * scale) / H_IN
    cx = left + (width - draw_w) / 2.0
    cy = bottom + (height - draw_h) / 2.0
    iax = fig.add_axes([cx, cy, draw_w, draw_h])
    iax.imshow(im)
    iax.axis('off')


def draw_figure_slide(
    pdf: PdfPages,
    section: str,
    title: str,
    slide_num: int,
    img_path: Path,
    takeaways: list[tuple[str, str, str]],
) -> None:
    """Standard layout: crisp full-width figure on top + 3 concise KPI/takeaway cards along bottom."""
    fig, ax = new_slide(dark=False)
    draw_header(ax, section, title, slide_num)

    # White frame for figure
    ax.add_patch(FancyBboxPatch(
        (0.030, 0.225), 0.940, 0.625,
        boxstyle='round,pad=0.004,rounding_size=0.010',
        facecolor='white', edgecolor=BORDER, linewidth=0.9, zorder=1,
    ))
    place_image(fig, img_path, (0.036, 0.232, 0.928, 0.610))

    n = len(takeaways)
    gap = 0.016
    total_w = 0.940
    card_w = (total_w - gap * (n - 1)) / n
    for i, (accent, head, body) in enumerate(takeaways):
        cx = 0.030 + i * (card_w + gap)
        ax.add_patch(FancyBboxPatch(
            (cx, 0.060), card_w, 0.148,
            boxstyle='round,pad=0.005,rounding_size=0.010',
            facecolor='white', edgecolor=BORDER, linewidth=0.9, zorder=2,
        ))
        ax.add_patch(Rectangle((cx, 0.060), 0.006, 0.148, facecolor=accent, edgecolor='none', zorder=3))
        ax.text(cx + 0.016, 0.193, head, color=accent, fontsize=9.8, fontweight='bold', va='top', zorder=4)
        ax.text(cx + 0.016, 0.156, body, color=SLATE, fontsize=8.8, va='top', linespacing=1.35, zorder=4)

    pdf.savefig(fig)
    plt.close(fig)


def build_pdf() -> None:
    plt.rcParams['font.family'] = 'DejaVu Sans'
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(OUT_PDF) as pdf:
        # ── SLIDE 1: Cover ──────────────────────────────────────────────────
        fig, ax = new_slide(dark=True)
        ax.add_patch(Rectangle((0.0, 0.0), 0.018, 1.0, facecolor=AMBER, edgecolor='none', zorder=2))
        ax.add_patch(Rectangle((0.06, 0.84), 0.26, 0.045, facecolor='#1E293B', edgecolor='#38BDF8', linewidth=1.0, zorder=2))
        ax.text(0.19, 0.862, 'INTRODUCTION TO DATA SCIENCE', color='#38BDF8', fontsize=9.5,
                fontweight='bold', ha='center', va='center', zorder=3)

        ax.text(0.06, 0.76, 'Hava Kalitesi Tahmininde Model Seçimi\nKırılganlığı ve İleri Dönem Performansı',
                color='white', fontsize=28.0, fontweight='bold', va='top', linespacing=1.25, zorder=3)
        ax.text(0.06, 0.565,
                'Does Model-Selection Fragility Predict Forward Forecasting Regret?\n'
                'UCI Beijing 12 İstasyon Ertesi Gün PM2.5 Tahmininde 21 Aylık Ampirik Denetim (Aşama 4–8 + B1–B5)',
                color='#CBD5E1', fontsize=12.5, va='top', linespacing=1.45, zorder=3)

        kpis = [
            ('1.344', 'Ana + Kilitli Test\nModel Koşusu (0 Hata)', '#38BDF8'),
            ('21 Ay × 7 Kurulum', '15 Ay Geliştirme +\n6 Ay Kilitli Nihai Test', '#F59E0B'),
            ('%99,20 vs %0,80', 'Kurulum Seçimi Payı vs\n10-Seed RF Gürültüsü', '#34D399'),
            ('IEEE BigData 2027', 'Hedef Yayın Platformu\n(Workshop / Short Track)', '#C084FC'),
        ]
        for i, (val, lbl, col) in enumerate(kpis):
            kx = 0.06 + i * 0.225
            ax.add_patch(FancyBboxPatch(
                (kx, 0.27), 0.205, 0.175,
                boxstyle='round,pad=0.006,rounding_size=0.012',
                facecolor='#1E293B', edgecolor='#334155', linewidth=1.1, zorder=2,
            ))
            ax.add_patch(Rectangle((kx, 0.438), 0.205, 0.007, facecolor=col, edgecolor='none', zorder=3))
            ax.text(kx + 0.015, 0.415, val, color=col, fontsize=15.0, fontweight='bold', va='top', zorder=4)
            ax.text(kx + 0.015, 0.348, lbl, color='#E2E8F0', fontsize=9.2, va='top', linespacing=1.35, zorder=4)

        ax.plot([0.06, 0.94], [0.195, 0.195], color='#334155', linewidth=1.0, zorder=2)
        ax.text(0.06, 0.155, 'Proje Ekibi:  Yunus Dalkıran · Muhammet Mustafa Özbey · Furkan Akdağ · Yahya Aydilek · Emir Çalışkan',
                color='#F1F5F9', fontsize=10.5, fontweight='bold', va='center', zorder=3)
        ax.text(0.06, 0.105, 'Ders Sorumlusu: Arş. Gör. Mert Sülük  |  Kod Deposu: github.com/cess4s/model-selection-fragility (Private)  |  01.01.2027',
                color='#94A3B8', fontsize=9.2, va='center', zorder=3)
        pdf.savefig(fig)
        plt.close(fig)

        # ── SLIDE 2: Problem, Definitions, Hypotheses & Rules ──────────────
        fig, ax = new_slide()
        draw_header(ax, '1 · Motivasyon ve Araştırma Sorusu', 'Tek Doğrulama Penceresi Ne Kadar Güvenilir?', 2)

        draw_card(
            ax, 0.035, 0.485, 0.445, 0.355,
            title='Araştırma Problemi ve Boşluk',
            body_lines=[
                '• Uygulamada model seçimi tek bir eğitim/doğrulama',
                '  penceresi ve tek hata metriği üzerinden yapılır.',
                '• Eğitim süresi (12/18/24 ay), doğrulama ufku (1/2/3 ay)',
                '  ve özellik geçmişi (7/14/28 gün) gibi makul kararlar',
                '  kazanan model ailesini sıkça değiştirebilir.',
                '• Sınanan soru: Komşu kurulumlardaki bu kırılganlık',
                '  izleyen aydaki gerçek seçim kaybını haber verir mi?',
            ],
            accent=BLUE, line_step=0.039,
        )

        draw_card(
            ax, 0.500, 0.485, 0.465, 0.355,
            title='Ön-Kayıtlı Ölçüler ve Hipotez (H1)',
            body_lines=[
                '• Seçim Kırılganlığı F(t) ∈ [0, 1]:',
                '  Temel kazananı (base) değiştiren komşu kurulum oranı (/6).',
                '• İleri Ay Seçim Kaybı R(t) ≥ 0 (µg/m³):',
                '  MAE(Kural A, ileri ay) − min_4_model MAE(ileri ay).',
                '• Hipotez H1: F(t) arttıkça R(t) pozitif yönde artar.',
                '• Alternatif Yön (Aşama 0): İlişki bulunamazsa analiz',
                '  tercihlerinin sıralama etkisini açıklayan duyarlılık teşhisi.',
            ],
            accent=AMBER, line_step=0.039,
        )

        draw_card(
            ax, 0.035, 0.075, 0.930, 0.375,
            title='Önceden Sabitlenen Üç Seçim Kuralı (İleri Aya Kesin Kör — Karşı-Olgusal Doğrulamalı)',
            body_lines=[
                '• Kural A (Temel Kurulum):  base (12 ay eğitim / 3 ay doğrulama / 7 gün geçmiş) kurulumunda 1. sıradaki model.',
                '• Kural B (Çoğunluk Oyu):   7 doğrulama kurulumunda en sık 1. olan model (eşitlikte ortalama sıra → sadelik sırası).',
                '• Kural C (Ortalama Sıra):   7 doğrulama kurulumunda en düşük ortalama dereceye (tamsayı sıra toplamı) sahip model.',
                '',
                '• Ana Metrik: 12 istasyonun eşit ağırlıklı ortalaması (istasyon-makro MAE, µg/m³); yardımcı metrik istasyon-makro RMSE.',
                '• Bağ Çözme: Mutlak tolerans 10⁻⁹ µg/m³; sadelik sırası Persistence → Ridge → Random Forest → XGBoost.',
                '• Belirsizlik Protokolü: 15 sıralı ayda 3 aylık hareketli blok bootstrap (MBB, L=3, B=10.000) + mevsim bloğu çıkarma.',
            ],
            accent=TEAL, line_step=0.041,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ── SLIDE 3: Dataset, EDA & Leakage Protection ─────────────────────
        fig, ax = new_slide()
        draw_header(ax, '2 · Veri Seti ve Aşama 4–5 EDA', 'UCI Beijing PM2.5: Sağ Çarpıklık, Mevsimsel Kayma ve Sızıntı Sınırı', 3)

        ax.add_patch(FancyBboxPatch(
            (0.035, 0.325), 0.620, 0.520,
            boxstyle='round,pad=0.004,rounding_size=0.010',
            facecolor='white', edgecolor=BORDER, linewidth=0.9, zorder=1,
        ))
        place_image(fig, S5_DIR / 'fig1_target_distribution_and_splits.png', (0.041, 0.332, 0.608, 0.506))

        draw_card(
            ax, 0.675, 0.325, 0.290, 0.520,
            title='Veri Profili ve Kurallar',
            body_lines=[
                '• Kaynak: UCI Beijing (CC BY 4.0)',
                '  420.768 saatlik satır, 12 istasyon',
                '  0 tekrarlı saat, 0 eksik zaman',
                '• Hedef (d+1): En az 18 saat',
                '  368 gün (<18s) dışlandı; doldurulmaz',
                '  17.152 geçerli hedef (15.036 dev,',
                '  2.116 kilitli test: 2016-09..2017-02)',
                '• Güçlü mekânsal bağ: r = 0,951',
                '• Kesintiler: Aotizhongxin maks 343s',
                '• Rejim farkı: Dev 77,8 vs Test 92,3',
            ],
            accent=BLUE, body_size=9.1, line_step=0.041,
        )

        draw_card(
            ax, 0.035, 0.065, 0.930, 0.230,
            title='Katı Nedensellik ve Veri Sızıntısı Koruması (Kişi 3 Bağımsız Denetimi ile Doğrulandı)',
            body_lines=[
                '• Ortak 28 Günlük Isınma (d ≥ 2013-03-28, hedef ≥ 2013-03-29): 7, 14 ve 28 günlük matrisler birebir 14.715 geliştirme satırını paylaşır (0/0 anahtar farkı).',
                '• Yalnız Nedensel Girdiler: Geçmiş PM2.5 + 6 meteoroloji (TEMP, PRES, DEWP, RAIN, WSPM, dairesel wd_sin/cos) + takvim + istasyon; diğer 5 kirletici kapsam dışı.',
                '• Eğitim-İçi Ön İşleme: Medyan doldurma, one-hot kodlama ve Ridge ölçekleyicisi yalnızca her koşunun eğitim diliminde fit edilir; gelecek pertürbasyon testi %100 geçti.',
            ],
            accent=TEAL, body_size=9.0, line_step=0.045,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ── SLIDE 4: Experimental Matrix & Audit Architecture ──────────────
        fig, ax = new_slide()
        draw_header(ax, '3 · Deney Tasarımı (Aşama 8 + B1–B5)', '7 Kurulumlu Kayan Protokol, 4 Sabit Aday ve SHA-256 Denetimi', 4)

        draw_card(
            ax, 0.035, 0.455, 0.455, 0.390,
            title='7 Tek-Değişkenli Doğrulama Kurulumu',
            body_lines=[
                '• base (Referans):   12 ay eğitim | 3 ay doğr. | 7 gün geçmiş',
                '• train18 / train24: 18 ve 24 ay eğitim (3 ay doğr., 7g)',
                '• val1 / val2:       1 ve 2 ay doğrulama (12 ay eğt., 7g)',
                '• hist14 / hist28:   14 ve 28 gün özellik geçmişi (12/3)',
                '',
                '• Ortak İleri Ay (forward_common): Seçim sonrası 4 aday',
                '  son 12 ay / 7 günle tek kez yeniden fit edilir (ay içi refit yok).',
            ],
            accent=BLUE, body_size=9.4, line_step=0.041,
        )

        draw_card(
            ax, 0.510, 0.455, 0.455, 0.390,
            title='4 Sabit Aday Model (Pilot Sonrası Donduruldu)',
            body_lines=[
                '• Persistence:       d günü PM2.5 (istasyon ffill → eğt. medyanı)',
                '• Ridge:             alpha=1.0, svd, StandardScaler (kırpılmamış)',
                '• Random Forest:     100 ağaç, max_depth=10, min_leaf=5',
                '• XGBoost:           100 ağaç, max_depth=4, lr=0.05, hist/CPU',
                '',
                '• Hiperparametreler Aşama 6 pilotundan sonra donduruldu;',
                '  Aşama 8 ve kilitli test sonuçlarına göre ayarlama yapılmadı.',
            ],
            accent=AMBER, body_size=9.4, line_step=0.041,
        )

        draw_card(
            ax, 0.035, 0.070, 0.930, 0.355,
            title='Üç Katmanlı Denetim ve Genişletilmiş B1–B5 Analiz Mimarisi',
            body_lines=[
                '• Aşama 8 Geliştirme (2015-06 .. 2016-08): 15 ay × 32 koşu × 2 seed (42, 43) = 960/960 başarılı koşu, 820.960 tahmin satırı.',
                '• Bağımsız Kişi 3 Denetimi (src/audit_stage8.py): 8 dondurulmuş kaynak dosyasının SHA-256 doğrulaması, 12.480 skor satırında',
                '  maks |fark| = 4,3×10⁻¹⁴ µg/m³ ve Kişi 2 F/R/A/B/C tablosuyla 15/15 ayda sıfır sapmalı mutabakat.',
                '• Step B1 (Kilitli Nihai Test, 2016-09 .. 2017-02): 6 ay × 32 koşu × 2 seed = 384/384 başarılı koşu (2.116 ileri ay satırı).',
                '• Step B2–B5 Kök Neden Paketleri: MAE–RMSE tersine dönüşü (B2), H1 başarısızlık/istasyon/olay teşhisi (B3), Ridge patolojisi',
                '  & 6/12/18/24 ay refit ablasyonu (B4) ve 10-seed (42..51) RF ANOVA + 1.000-ağaçlı torbalama (B5).',
            ],
            accent=TEAL, body_size=9.3, line_step=0.044,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ── SLIDE 5: Fig 01 — 21-Month Fragility & B1 Reversal ─────────────
        draw_figure_slide(
            pdf,
            '4 · Ana Bulgular (Aşama 8 + Step B1)',
            '21 Aylık Seçim Kırılganlığı Haritası ve Kilitli Test Tersine Dönüşü',
            5,
            B6_DIR / 'fig01_selection_fragility_timeline.png',
            [
                (BLUE, 'Yüksek Kırılganlık F(t)', 'Geliştirmede 12/15 (F=0,378),\nkilitli testte 6/6 ayda (F=0,528)\nkomşu kurulum kazananı değişti.'),
                (RED, 'H1 Hipotezi Reddedildi', 'Geliştirme ρS(F,R) = −0,263\n(MBB %95: [−0,571, +0,200]);\n21 ayda ρS = −0,209 (pozitif değil).'),
                (AMBER, 'Kilitli Testte Sert Tersine Dönüş', 'Geliştirmede lider Persistence (37,84)\nkilitli testte 55,39’a çöktü;\nXGB (48,39) ve RF (48,47) öne geçti.'),
            ],
        )

        # ── SLIDE 6: Main Results Table & A/B/C Analysis ───────────────────
        fig, ax = new_slide()
        draw_header(ax, '5 · Ana Sonuç Tablosu ve A/B/C Kuralları', 'Çoklu-Kurulum Oylaması (B/C) Tek Kurulumu (A) Geçmedi', 6)

        headers = ['Strateji / Model', 'Dev (15m)\nMAE', 'Dev (15m)\nRMSE', 'Locked (6m)\nMAE', 'Locked (6m)\nRMSE', 'Birleşik (21m)\nMAE', 'Birleşik (21m)\nRMSE']
        rows_tbl = [
            ['Sabit Persistence', '37,835', '54,176', '55,393', '75,725', '42,851', '60,333'],
            ['Sabit Ridge (raw, a=1)', '42,407', '53,052', '51,055', '67,286', '44,878', '57,119'],
            ['Sabit Random Forest', '38,543', '50,174', '48,470', '64,485', '41,379', '54,263'],
            ['Sabit XGBoost', '39,009', '49,801', '48,388', '65,116', '41,689', '54,177'],
            ['Kural A (MAE seçimi)', '37,872', '53,079', '48,736', '65,987', '40,976', '56,767'],
            ['Kural B (Çoğunluk oyu)', '38,281', '53,398', '48,531*', '64,547', '41,210', '56,583'],
            ['Kural C (Ortalama sıra)', '38,073', '53,133', '48,664', '64,699', '41,099', '56,438'],
            ['Kural A (RMSE seçimi, B2)', '39,284', '51,786', '48,347', '65,129', '41,874', '55,598'],
            ['Geriye Dönük Oracle (ref.)', '35,344', '47,563', '47,915', '63,698', '38,935', '52,173'],
        ]
        t_ax = fig.add_axes([0.035, 0.340, 0.930, 0.500])
        t_ax.axis('off')
        tbl = t_ax.table(
            cellText=rows_tbl,
            colLabels=headers,
            loc='center',
            cellLoc='center',
            colWidths=[0.28, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12],
            bbox=[0.0, 0.0, 1.0, 1.0],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.6)
        bold_cells = {(1, 1), (3, 4), (4, 2), (4, 3), (4, 6), (5, 1), (5, 5), (6, 3), (6, 4), (7, 6)}
        for (r_i, c_i), cell in tbl.get_celld().items():
            cell.set_edgecolor('#CBD5E1')
            if r_i == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color='white', fontweight='bold', fontsize=9.6)
            elif r_i == len(rows_tbl):
                cell.set_facecolor('#EEF2FF')
                cell.set_text_props(color=NAVY, style='italic')
            elif r_i in (5, 6, 7):
                cell.set_facecolor('#F0F9FF' if r_i == 5 else '#F8FAFC')
            else:
                cell.set_facecolor('white' if r_i % 2 == 1 else '#F8FAFC')
            if c_i == 0 and r_i > 0:
                cell._loc = 'left'
                cell.set_text_props(fontweight='bold' if r_i in (5, 6, 7) else 'normal')
            if (r_i, c_i) in bold_cells:
                cell.set_text_props(fontweight='bold', color=BLUE)

        draw_card(
            ax, 0.035, 0.065, 0.455, 0.245,
            title='Geliştirme (15 Ay): A/B/C Eşleşmiş Farklar',
            body_lines=[
                '• B − A = +0,409 µg/m³ (MBB %95: [0,000, +0,818]);',
                '  B farklılaştığı 2/15 ayda da (2016-07/08) daha kötü.',
                '• C − A = +0,201 µg/m³ (MBB %95: [−0,040, +0,604]).',
                '• Kural A tüm 21 ayda sabit tüm adayları geçti (40,98).',
            ],
            accent=BLUE, body_size=9.1, line_step=0.041,
        )
        draw_card(
            ax, 0.510, 0.065, 0.455, 0.245,
            title='Kilitli Test (6 Ay): *Seed-42 İstisnası ve Uyum',
            body_lines=[
                '• Kural A, Persistence’ı 6/6 ayda eleyerek −6,658 µg/m³',
                '  kazanç sağladı (48,74 vs 55,39 µg/m³).',
                '• *Seed 42’deki B−A = −0,204 tek-seed istisnasıdır:',
                '  diğer 9/10 RF seedinde (43..51) A, B’den üstündür!',
            ],
            accent=AMBER, body_size=9.1, line_step=0.041,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ── SLIDE 7: Fig 02 — B2 MAE vs RMSE Reversal ──────────────────────
        draw_figure_slide(
            pdf,
            '6 · Kök Neden 1 — Step B2',
            'MAE vs. RMSE Metrik Tersine Dönüşü ve Aşırı-Kuyruk Ağırlığı',
            7,
            B6_DIR / 'fig02_mae_vs_rmse_reversal.png',
            [
                (RED, 'Sert Kurulum Tersine Dönüşü', 'Doğrulama kazananı geliştirmede\n59/105 (%56,2), kilitli testte 15/42\n(%35,7) değişti; Kural A 10/21 ay flip.'),
                (BLUE, 'RMSE Kırılganlığı İkiye Katladı', 'Geliştirmede F_RMSE = 0,678\n(F_MAE = 0,378); RMSE seçimi RMSE’yi\n−1,29 azaltırken MAE’yi +1,41 artırdı.'),
                (AMBER, 'Kuyruk Yoğunlaşma Mekanizması', 'Persistence en düşük medyana (22,3)\nsahip ama en kötü %5 günde karesel\nhatanın %60,7’sini üretiyor.'),
            ],
        )

        # ── SLIDE 8: Fig 03 — B3 H1 Failure, Stations, High Events ─────────
        draw_figure_slide(
            pdf,
            '7 · Kök Neden 2 — Step B3',
            'H1 Neden Çöktü? Rejim Kayması, 12 İstasyon ve Yüksek Olaylar',
            8,
            B6_DIR / 'fig03_h1_failure_and_extremes.png',
            [
                (RED, 'İki Yapısal Kırılma Modu', '8/21 ay "zararsız yakın-beraberlik"\n(yüksek F, düşük R); 5/21 ay "oybirliğiyle\nkaçırma" (2015-12: F=0, R=8,58).'),
                (BLUE, 'Asıl Sürücü: Rejim Sıçraması', '|val1 → fwd Persistence shift| ile\nR(t) korelasyonu dev’de ρS=+0,705\n(r=+0,802), 21 ayda ρS=+0,535.'),
                (TEAL, 'İstasyon & Yüksek Olay (q90)', 'Kilitli testte ML 12/12 istasyonda önde.\nAncak q90 ataklarında ML eksik öngörüyor\n(POD 0,34–0,39 vs Pers 0,57; Kural B CSI 0,41).'),
            ],
        )

        # ── SLIDE 9: Fig 04 — B4 Ridge Pathology & Refit Ablation ──────────
        draw_figure_slide(
            pdf,
            '8 · Kök Neden 3 — Step B4',
            'Ridge hist28 Patolojisi, Düzeltmeler ve Refit Penceresi Ablasyonu',
            9,
            B6_DIR / 'fig04_ridge_pathology_and_refit.png',
            [
                (RED, 'Çoklu Doğrusallık & Negatif Tahmin', 'Kopya wd_cos_* + lag bağımlılığıyla\ncond ≈ 6×10¹⁷–5×10²⁰; hist28’de %2,43\nnegatif tahmin (min −116,2 µg/m³).'),
                (TEAL, 'clip0 + alpha=100 vs log1p', 'clip0+a100, hist28 MAE’sini −3,83\nazalttı (bias +0,40). log1p ciddi\nnegatif yanlılık (−15,1) üretti.'),
                (AMBER, 'Refit Penceresi (6/12/18/24 Ay)', '6 aylık refit mevsim döngüsünü kaçırıp\ntüm modelleri bozdu (+3,7..+13,2).\nKilitli testte ağaçlar için 12 ay optimal.'),
            ],
        )

        # ── SLIDE 10: Fig 05 — B5 Multi-Seed RF ANOVA ──────────────────────
        draw_figure_slide(
            pdf,
            '9 · Kök Neden 4 — Step B5',
            '10-Seed (42..51) RF ANOVA Ayrıştırması ve 1.000-Ağaçlı Torbalama',
            10,
            B6_DIR / 'fig05_multiseed_rf_variance.png',
            [
                (BLUE, '%99,20 Kurulum vs %0,80 Seed', 'Ay-içi doğrulama varyansının %99,20’si\nkurulum tercihinden, yalnız %0,80’i RF\nseed gürültüsünden (std = 0,357 µg/m³).'),
                (TEAL, 'Flips Yalnız Yakın-Beraberlikte', 'Seed değişimleri gap < 0,45 µg/m³\naylarında toplanır; 16/21 ayda\nKural A’da %0 seed değişimi vardır.'),
                (AMBER, '10/10 Seedde Sağlam Sonuç', '10/10 seedde dev ρS(F,R) < 0;\n9/10 seedde kilitli testte A < B.\n1.000 ağaç F=0,397’yi yok etmedi.'),
            ],
        )

        # ── SLIDE 11: Fig 06 — Cross-Stage Synthesis ───────────────────────
        draw_figure_slide(
            pdf,
            '10 · Bütüncül Sentez (B1–B5)',
            'Etki Büyüklükleri Karşılaştırması ve Ampirik Karar Tablosu',
            11,
            B6_DIR / 'fig06_cross_stage_synthesis.png',
            [
                (NAVY, 'Rejim & Tasarım > Rastgelelik', 'Aylık rejim (13,77), refit (15,08) ve\nkurulum farkı (3,98), RF seed gürültüsü\n(0,54) ve 10× torbalamanın (0,08) çok üstünde.'),
                (BLUE, 'Operasyonel Çıkarım', 'Komşu pencere oylaması yerine: metrik–\nkuyruk uyumu, rejim izleme, ≥12 ay refit\nve doğrusal kırpma/düzenlileştirme kritik.'),
                (TEAL, 'Yöntemsel Katkı', 'H1’in dürüst reddi + 4 mekanik teşhis,\nkurulum duyarlılığını tek çatı altında\nkanıtlayan tekrarlanabilir bir denetimdir.'),
            ],
        )

        # ── SLIDE 12: Limitations, Conclusion & IEEE BigData Roadmap ───────
        fig, ax = new_slide()
        draw_header(ax, '11 · Sınırlılıklar, Sonuç ve İleri Çalışma', 'Dürüst Kapsam Sınırları ve IEEE BigData 2027 Yol Haritası', 12)

        draw_card(
            ax, 0.035, 0.450, 0.455, 0.395,
            title='Dürüst Sınırlılıklar',
            body_lines=[
                '• Tek şehir / tek veri seti: Pekin 12 istasyon (r = 0,951);',
                '  farklı iklim ve şehirlere doğrudan genellenemez.',
                '• Sınırlı örneklem: 21 örtüşen aylık pencere — korelasyonlar',
                '  betimseldir, nedensellik kanıtı değildir.',
                '• 4 klasik model ailesi: Sabit pilot hiperparametreleri;',
                '  derin öğrenme ve LightGBM/CatBoost kapsam dışı.',
                '• EDA sınırı: Test hedef dağılımı Aşama 4–5’te betimsel',
                '  incelendi (modelleme/seçimde kesinlikle kullanılmadı).',
            ],
            accent=RED, body_size=9.2, line_step=0.040,
        )

        draw_card(
            ax, 0.510, 0.450, 0.455, 0.395,
            title='IEEE BigData 2027 Hazırlık Yol Haritası',
            body_lines=[
                '• Mevcut Kapsamla Hedef: IEEE BigData 2027 Workshop /',
                '  Short Paper Track (6 sayfa IEEEtran; yedek: UBMK 2027).',
                '• P0 (Gönderim öncesi): Overleaf PDF derleme, kurum/e-posta,',
                '  4 ön baskı kontrolü, IEEE PDF eXpress & benzerlik taraması.',
                '• P1 (Ana Track 10 sayfa için — reports/ieee_bigdata_roadmap.md):',
                '  1) 2. açık şehir/hava kalitesi ağı ekleme',
                '  2) LightGBM + modern zaman serisi modeli ekleme',
                '  3) Diebold–Mariano & Model Confidence Set testleri',
            ],
            accent=AMBER, body_size=9.2, line_step=0.040,
        )

        draw_card(
            ax, 0.035, 0.075, 0.930, 0.340,
            title='Ana Sonuç ve Tekrarlanabilirlik Özeti',
            body_lines=[
                '1. Analiz tercihleri (pencere, metrik, ön işleme) model seçimini ciddi biçimde değiştirir (%99,20 kurulum payı vs %0,80 RF seed gürültüsü).',
                '2. Buna karşın komşu kırılganlığı F(t) ileri ay kaybını pozitif öngörmez (10/10 RF seedinde ρS < 0) ve B/C oylaması A’yı tutarlı biçimde geçmez.',
                '3. İleri ay hatasını asıl belirleyen etkenler rejim kayması (ρS = +0,705), MAE–RMSE kuyruk tersine dönüşü ve model koşullandırmasıdır.',
                '',
                '• Tam Tekrarlanabilirlik: 8 dondurulmuş dosya SHA-256 doğrulamalı, 960+384 koşu sıfır hata, 14 modülde 61 birim testi, hazır IEEEtran',
                '  bildiri kaynağı (paper/main.tex + references.bib) ve 6 adet 300 DPI figür (reports/b6_figures/).  Teşekkürler — Sorularınız?',
            ],
            accent=TEAL, body_size=9.5, line_step=0.043,
        )
        pdf.savefig(fig)
        plt.close(fig)

    print(f'Generated 12-slide presentation -> {OUT_PDF} ({OUT_PDF.stat().st_size // 1024} KB)')


if __name__ == '__main__':
    build_pdf()
