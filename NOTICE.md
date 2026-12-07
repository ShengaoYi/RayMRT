# Third-party code and data

- `raymrt/_utci_polynomial.py`: the UTCI regression polynomial of Bröde et al. (2012) as written in
  pythermalcomfort 3.4.4 (MIT licence, © Tartarini & Schiavon). `raymrt/comfort.py` follows the same
  package's formulation of PET (Walther & Goestchel 2018) and of the two-node model for SET*.
- `raymrt/conduction.py` and `raymrt/convection.py`: taken from the authors' own SOLWEIG surface energy
  balance code.
- Public data read by `raymrt.public_data` keep their own licences, recorded in the manifest written with
  every input set: Overture Maps (ODbL / CDLA by layer), ESA WorldCover (CC BY 4.0), Copernicus DEM
  (free, attribution required), USGS 3DEP (public domain), Meta / WRI canopy height (CC BY 4.0),
  ERA5-Land (Copernicus licence), NOAA NCEI ISD (public domain); optional, read from Google Earth Engine:
  GlobalBuildingAtlas (CC BY-NC 4.0, non-commercial use only) and Google GEM-15 (CC BY 4.0, "This dataset
  is produced by Google").
