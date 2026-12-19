# Third-Party Notices & Citations

This repository includes the following upstream open-source research projects as unmodified Git submodules under `third_party/`. Each project remains governed by its original license and copyright notice.

---

## 1. DRAMDig

- **Submodule Path**: `third_party/DRAMDig`
- **Upstream Repository**: https://github.com/dramdig/DRAMDig
- **Pinned Commit**: `e9a1213f2c060a4c9de2db3766be314c24c93cd3`
- **License**: Apache License 2.0 (see [`third_party/DRAMDig/LICENSE`](third_party/DRAMDig/LICENSE))
- **Paper**: Minghua Wang, Zhi Zhang, Yueqiang Cheng, and Surya Nepal, *"DRAMDig: A Knowledge-assisted Tool to Uncover DRAM Address Mapping"*, 57th ACM/IEEE Design Automation Conference (DAC), 2020.

### BibTeX

```bibtex
@inproceedings{wang2020dramdig,
  author    = {Wang, Minghua and Zhang, Zhi and Cheng, Yueqiang and Nepal, Surya},
  title     = {{DRAMDig}: A Knowledge-assisted Tool to Uncover DRAM Address Mapping},
  booktitle = {2020 57th ACM/IEEE Design Automation Conference (DAC)},
  year      = {2020},
  pages     = {1--6},
  doi       = {10.1109/DAC18072.2020.9218599},
  publisher = {IEEE}
}
```

---

## 2. Blacksmith

- **Submodule Path**: `third_party/blacksmith`
- **Upstream Repository**: https://github.com/comsec-group/blacksmith (branch `public`)
- **Pinned Commit**: `60bae8e591e39859252dbe6049d536bcb2fb5656`
- **Copyright & License**: MIT License, Copyright (c) 2021 ETH Zurich (see [`third_party/blacksmith/LICENSE`](third_party/blacksmith/LICENSE))
- **Paper**: Patrick Jattke, Victor van der Veen, Pietro Frigo, Stijn Gunter, and Kaveh Razavi, *"BLACKSMITH: Scalable Rowhammering in the Frequency Domain"*, IEEE Symposium on Security and Privacy (S&P), 2022.

### BibTeX (Paper & Software Artifact)

```bibtex
@inproceedings{jattke2022blacksmith,
  author    = {Jattke, Patrick and van der Veen, Victor and Frigo, Pietro and Gunter, Stijn and Razavi, Kaveh},
  title     = {{BLACKSMITH}: Scalable Rowhammering in the Frequency Domain},
  booktitle = {2022 IEEE Symposium on Security and Privacy (SP)},
  year      = {2022},
  pages     = {711--724},
  doi       = {10.1109/SP46214.2022.9833720}
}

@misc{jattke2022blacksmith_code,
  author       = {Jattke, Patrick and van der Veen, Victor and Frigo, Pietro and Gunter, Stijn and Razavi, Kaveh},
  title        = {{BLACKSMITH}: Scalable Rowhammering in the Frequency Domain (Software Artifact)},
  year         = {2022},
  month        = may,
  copyright    = {MIT License},
  doi          = {20.500.11850/525013},
  howpublished = {\url{https://github.com/comsec-group/blacksmith}}
}
```
