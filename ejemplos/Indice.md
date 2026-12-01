# ETCCDI Precipitation Indices —

The ETCCDI (Expert Team on Climate Change Detection and Indices) indices are a standardized set of 27 climate metrics. Of these, 11 focus on "precipitation" and allow for the assessment of the frequency, intensity, and duration of extreme events (such as droughts or torrential rainfall).

These indices can be divided into the following main categories:

| Category | ID | Name | Definition | Units |
|-----------|----|--------|------------|----------|
|**Threshold or Frequency**|**R10mm**| Number of heavy precipitation days | Annual or seasonal count when PR ≥ 10 mm/day | days |
| |**R20mm**| Number of very heavy precipitation days | Annual or seasonal count when PR ≥ 20 mm/day | days |
|-----------|----|--------|------------|----------|
|**Absolute**|**RX1day**| Max. 1-day precipitation | Maximum monthly 1-day precipitation | mm |
| |**RX5day**| Max. 5-day precipitation | Maximum monthly 5-day precipitation | mm |
|-----------|----|--------|------------|----------|
|**Basic**|**SDII**| Simple daily intensity index | Total precipitation / wet days | mm/day |
| |**PRCPTOT**| Total annual precipitation on wet days | Total annual precipitation from wet days (≥ 1 mm) | mm |
|-----------|----|--------|------------|----------|
|**Duration**|**CDD**| Consecutive dry days | Maximum number of consecutive days when PR < 1 mm | days |
| |**CWD**| Consecutive wet days | Maximum number of consecutive days with PR ≥ 1 mm | days |
|-----------|----|--------|------------|----------|
|**Percentiles**|**R95p**| Very wet days | Total annual or seasonal precipitation accumulated on days > 95th percentile | mm |
| |**R99p**| Extremely wet days | Total annual or seasonal precipitation accumulated on days > 99th percentile | mm |


Definitions according to [ETCCDI](http://etccdi.pacificclimate.org/list_27_indices.shtml)

<br><br>
<!--
This notebook demonstrates how to import and use the functions from the package.
-->

The `ETCCDI_precipitacion` package contains **two main modules**:

| Module | Function | Description |
|--------|-------|-------------|
| `Processing` | `ETCCDI_precip_malla` | Indices for gridded NetCDF data (uses CDO) |
| | `ETCCDI_precip_in_situ` | Indices for station data (`.txt` → `.xlsx`) |
| `Plotting` | `ETCCDI_precip_plot_in_situ` | Time series plots with trends (in situ) |
| | `ETCCDI_precip_plot_malla` | Maps of indices and trends (NetCDF) |

---
**Recommended kernel:** `ETCCDI_precipitacion`

<br><br>
# Data

For processing examples. The data can be downloaded from [Google Drive](https://drive.google.com/drive/folders/1wbFDAn4ynhvvTR0ZgC6kDK7mfvIKsHIN?usp=drive_link)

<br><br>
# Data Processing -

## Gridded
- Frequency [Examples](Indices_Frecuencia_Malla.ipynb)
- Absolute [Examples](Indices_Absolutos_Malla.ipynb)
- Duration [Examples](Indices_Duracion_Malla.ipynb)
- Basic [Examples](Indices_Basicos_Malla.ipynb)
- Percentiles [Examples](Indices_Percentiles_Malla.ipynb)


## In Situ
- Frequency [Examples](Indices_Frecuencia_In_Situ.ipynb)
- Duration [Examples](Indices_Duracion_In_Situ.ipynb)
- Absolute [Examples](Indices_Absolutos_In_Situ.ipynb)
- Basic [Examples](Indices_Basicos_In_Situ.ipynb)
- Percentiles [Examples](Indices_Percentiles_In_Situ.ipynb)


<br><br>
# Data Plotting -
Gridded
- Frequency [Examples](Indices_Frecuencia_Malla_Plot.ipynb)
- Absolute [Examples](Indices_Absolutos_Malla_Plot.ipynb)
- Duration [Examples](Indices_Duracion_Malla_Plot.ipynb)
- Basic [Examples](Indices_Basicos_Malla_Plot.ipynb)
- Percentiles [Examples](Indices_Percentiles_Malla_Plot.ipynb)

# In Situ
- Frequency [Examples](Indices_Frecuencia_In_Situ_Plot.ipynb)
- Absolute [Examples](Indices_Absolutos_In_Situ_Plot.ipynb)
- Duration [Examples](Indices_Duracion_In_Situ_Plot.ipynb)
- Basic [Examples](Indices_Basicos_In_Situ_Plot.ipynb)
- Percentile [Examples](Indices_Percentiles_In_Situ_Plot.ipynb)



<br><br>
<!--# Replicating the example Jupyter notebooks -

[Steps](Pasos_replicar_ejemplos.md) -->
