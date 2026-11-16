# Behind Blue Eyes

This work is linked to a series of blog posts :
1. [https://blog.bendabir.com/blog/behind-blue-eyes-part-1/](https://blog.bendabir.com/blog/behind-blue-eyes-part-1/)
2. [https://blog.bendabir.com/blog/behind-blue-eyes-part-2/](https://blog.bendabir.com/blog/behind-blue-eyes-part-2/)
3. [https://blog.bendabir.com/blog/behind-blue-eyes-part-3/](https://blog.bendabir.com/blog/behind-blue-eyes-part-3/)

Data and analysis are based on the following study :

> Hashem, F., Menicacci, C., & Granet, D. B. (2025). Iris color distribution in the United States of America. PLOS One, 20(9), e0312913. https://doi.org/10.1371/journal.pone.0312913

### Install

```bash
uv sync --all-extras --all-groups
uv pip check
uv run prek install
```

### Update

```bash
uv lock --upgrade
uv sync --all-extras --all-groups
uv pip check
```

### Files

- [`data/baseline_31a.csv`](data/baseline_31a.csv) : Raw data per state with grouped categories (Blue/Grey, Brown/Hazel and Green/Other).
- [`data/baseline_31b.csv`](data/baseline_31b.csv) : Same aggregated data as for `data/baseline_31a.csv` but with outliers removed in the Green/Other category for Arizona and California.
- [`data/baseline_29.csv`](data/baseline_29.csv) : Same aggregated data as for `data/baseline_31a.csv` but with Arizona and California removed.
