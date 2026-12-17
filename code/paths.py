"""Locations of results, data and figures, relative to the repository (override with environment variables)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_SIM = os.environ.get('MCD_RES_SIM', os.path.join(ROOT, 'results', 'sim'))
RES_AIS = os.environ.get('MCD_RES_AIS', os.path.join(ROOT, 'results', 'ais'))
AIS_DATA = os.environ.get('MCD_AIS_DATA', os.path.join(ROOT, 'data', 'ct_dma'))
FIG_DIR = os.environ.get('FIG_OUT', os.path.join(ROOT, 'figures'))
TAB_DIR = os.environ.get('MCD_TABLES', os.path.join(ROOT, 'tables'))
CACHE = os.path.join(ROOT, '.cache')
for _d in (RES_SIM, RES_AIS, FIG_DIR, TAB_DIR, CACHE):
    os.makedirs(_d, exist_ok=True)
