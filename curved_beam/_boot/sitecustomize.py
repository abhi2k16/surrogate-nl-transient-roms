"""Load the BLAS runtime before torch is imported, so that fea_engine imports without a duplicate-OpenMP abort (the same
workaround stage2.py of the flat-beam benchmark applies at its top). Loaded via PYTHONPATH=_boot, which worker
processes inherit. KMP_DUPLICATE_LIB_OK is deliberately not used."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
import numpy
_blas = numpy.eye(200)
_blas @ _blas
