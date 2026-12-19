<!-- Add banner here -->

# UniKP

<!-- Add buttons here -->
![GitHub release (latest by date including pre-releases)](https://img.shields.io/github/v/release/navendu-pottekkat/awesome-readme?include_prereleases)
![GitHub last commit](https://img.shields.io/badge/Last%20commit-May-critical)
![GitHub issues](https://img.shields.io/github/issues-raw/navendu-pottekkat/awesome-readme)
![GitHub pull requests](https://img.shields.io/github/issues-pr/navendu-pottekkat/awesome-readme)
![GitHub](https://img.shields.io/badge/license-gpl--3.0-informational)

<!-- Describe your project in brief -->
**Feel free to contact me via email at yuhanid147@gmail.com if you encounter any issues or have any questions.**

**Introduction of UniKP**

Prediction of enzyme kinetic parameters is essential for designing and optimizing enzymes for various biotechnological and industrial applications, but the limited performance of current prediction tools on diverse tasks hinders their practical applications. Here, we introduce UniKP, a unified framework based on pretrained language models for the prediction of enzyme kinetic parameters, including enzyme turnover number (*k*<sub>cat</sub>), Michaelis constant (*K*<sub>m</sub>), and catalytic efficiency (*k*<sub>cat</sub> / *K*<sub>m</sub>), from protein sequences and substrate structures. A two-layer framework derived from UniKP (EF-UniKP) has also been proposed to allow robust *k*<sub>cat</sub> prediction in considering environmental factors, including pH and temperature. In addition, four representative re-weighting methods are systematically explored to successfully reduce the prediction error in high-value prediction tasks. We have demonstrated the application of UniKP and EF-UniKP in several enzyme discovery and directed evolution tasks, leading to the identification of new enzymes and enzyme mutants with higher activity. UniKP is a valuable tool for deciphering the mechanisms of enzyme kinetics and enables novel insights into enzyme engineering and their industrial applications.

**Here is the framework of UniKP**
<p align="center">
  <img  src="Figures/UniKP.png" >
</p>

<!--
**Applications of UniKP**

This table summarizes representative progress made by uniKP in enzyme mining and evolution across diverse metabolic pathways and engineering applications, including the construction of high-efficiency biosynthesis platforms and the optimization of heterologous pathways. It provides a clear overview of the literature, enzyme types, target parameters, and applied mining/evolution strategies, serving as a quick reference for researchers. We also welcome broad collaboration with experimental biologists.

| DOI | Journal | Application | Enzyme | Target Parameters | Mining / Evolution |
|-----|---------|-------------|--------|-----------------|------------------|
| [10.1016/j.tibtech.2025.07.016](https://doi.org/10.1016/j.tibtech.2025.07.016) | *Trends Biotechnol.* | High-efficiency NeuAc biosynthesis | N-acetylglucosamine 2-epimerase (AGE)<br>NeuAc synthase (NeuB) | kcat | Enzyme mining |
| [10.1002/advs.202512736](https://doi.org/10.1002/advs.202512736) | *Adv Sci.* | High-efficiency chrysanthemic acid biosynthesis in E. coli | Farnesyl diphosphate synthase (ispA) | kcat / km | Enzyme mining |
| [10.1111/jipb.70048](https://doi.org/10.1111/jipb.70048) | *J Integr Plant Biol.* | De novo biosynthesis of irregular methyl β-elemene in microbes | C-methyltransferase (C-MT)<br>Germacrene A synthase (NpGAS) | kcat / km | Enzyme mining / evolution |
| [10.1021/acscatal.5c07044](https://doi.org/10.1021/acscatal.5c07044) | *ACS Catal.* | Stereoselective synthesis of chiral N-heterocyclic amines with nonadjacent stereocenters | ω-Transaminase (AlTA, engineered mutant M3) | kcat / km | Enzyme mining |
| [10.1016/j.ymben.2025.11.015](https://doi.org/10.1016/j.ymben.2025.11.015) | *Metab Eng.* | Novel amino acid-derived malonyl-CoA pathways for enhanced polyketide and lipid production in Yarrowia lipolytica | L-glutamate dioxygenase (IboH)<br>Aldolase (LtaE)<br>Monoamine oxidase (MAO)<br>Malonyl-CoA reductase C-terminal (MCR-C) | kcat / km | Enzyme mining |
| [10.1016/j.ymben.2025.01.006](https://doi.org/10.1016/j.ymben.2025.01.006) | *Metab Eng.* | De novo biosynthesis of 10-hydroxy-2-decenoic acid in Escherichia coli | CYP153AMaq | kcat / km | Enzyme evolution |
| [10.1021/acs.jafc.5c04270](https://doi.org/10.1021/acs.jafc.5c04270) | *J Agric Food Chem.* | NLactulose production via lactose isomerization | Dictyoglomus thermophilum cellobiose 2-epimerase (DithCE) | kcat / km | Enzyme evolution |
| [10.1016/j.ijbiomac.2025.140313](https://doi.org/10.1016/j.ijbiomac.2025.140313) | *Int J Biol Macromol.* | Enhanced ortho‑hydroxylation for salvianic acid A (SAA) biosynthesis | 4‑Hydroxyphenylacetate‑3‑hydroxylase (EcHpaB) | kcat / km | Enzyme evolution |
| [10.3390/catal14120905](https://doi.org/10.3390/catal14120905) | *Catalysts* | GABA production from MSG at neutral pH | Glutamate decarboxylase | kcat | Enzyme evolution |
| [10.1101/2024.09.02.610684](https://doi.org/10.1101/2024.09.02.610684) | *bioRxiv* | Comprehensive exploration of yeast underground metabolism and prediction of by-products for native and heterologous compounds | 2,057 yeast metabolic enzymes | kcat | None / Metabolic networks |
| ... | ... | ... | ... | ... | ... |
-->

## Applications of UniKP

![16 application studies in 4 research areas. Updated December 2026.](Figures/unikp-scope.svg)

[Highlights](#research-highlights) &nbsp;·&nbsp; [Publications](#selected-publications) &nbsp;·&nbsp; [Beyond applications](#beyond-applications) &nbsp;·&nbsp; [Contribute a study](#community-and-contributions)

[UniKP](https://doi.org/10.1038/s41467-023-44113-1) estimates enzyme kinetics from a protein sequence and a substrate structure. Researchers have used these predictions to choose enzymes for biochemical assays, compare engineered variants, and study metabolic pathways where experimental measurements are sparse.

![Enzyme discovery ranks candidates. Enzyme engineering compares variants. Metabolic engineering evaluates pathways. Systems biology models reaction networks.](Figures/unikp-landscape.svg)

UniKP estimates turnover number (<i>k</i><sub>cat</sub>), the Michaelis constant (<i>K</i><sub>m</sub>), and catalytic efficiency (<i>k</i><sub>cat</sub>/<i>K</i><sub>m</sub>).

### Research highlights

#### 01 &nbsp; Finding a sulfotransferase for tyrosine

> **1,000** homologs ranked &nbsp; → &nbsp; **5** tested &nbsp; → &nbsp; **~6.5×** the activity of the initial hit

Zhang and colleagues used UniKP to rank sulfotransferases by predicted <i>k</i><sub>cat</sub>/<i>K</i><sub>m</sub> for tyrosine. An *in vitro* assay confirmed the activity gain for the best candidate. None of the five candidates selected by sequence similarity alone exceeded the activity of the initial enzyme.

[Zhang et al. · Chemical Engineering Journal (2026)](https://doi.org/10.1016/j.cej.2026.177249) &nbsp;·&nbsp; Fig. 1B and Supplementary Fig. S3

#### 02 &nbsp; Testing variants for methyl β-elemene production

> **18,354** variants ranked &nbsp; → &nbsp; **7** tested &nbsp; → &nbsp; **1** produced more methyl β-elemene

Li and colleagues used UniKP twice, first to compare C-methyltransferases and then to rank germacrene A synthase variants by predicted <i>k</i><sub>cat</sub>/<i>K</i><sub>m</sub>. The team measured product formation for the seven highest-ranked variants. Three showed almost no activity despite their high predicted efficiency.

[Li et al. · Journal of Integrative Plant Biology (2026)](https://doi.org/10.1111/jipb.70048) &nbsp;·&nbsp; [Table 1 and Fig. 6A](https://www.hznu.edu.cn/upload/resources/file/2025/10/29/7907361.pdf)

#### 03 &nbsp; Comparing known and proposed reactions in yeast

> **Yeast-MetaTwin** &nbsp;·&nbsp; **59,865** reactions &nbsp;·&nbsp; **16,244** metabolites &nbsp;·&nbsp; **1,976** metabolic genes

Wu and colleagues studied *underground metabolism*, the network of side reactions that enzymes may catalyze in yeast. They used UniKP alongside other models to estimate <i>k</i><sub>cat</sub> and <i>K</i><sub>m</sub>. Predicted <i>K</i><sub>m</sub> values tended to be higher for these side reactions than for known reactions.

[Wu et al. · Nature Catalysis (2026)](https://doi.org/10.1038/s41929-026-01523-w) &nbsp;·&nbsp; [Supplementary Fig. 19](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41929-026-01523-w/MediaObjects/41929_2026_1523_MOESM1_ESM.pdf#page=22) &nbsp;·&nbsp; [Code](https://github.com/LiLabTsinghua/Yeast-MetaTwin)

### Selected publications

**15 journal articles and 1 preprint** · Each study is listed once under its primary application, including the three studies above.

<details>
<summary><strong>Enzyme discovery</strong> &nbsp;·&nbsp; 4 studies &nbsp;·&nbsp; Screening enzyme families</summary>

**[CEM 2.0: Co-evolution–guided mining of superior extremophilic proteins via a curated proteome database and protein language model](https://doi.org/10.1016/j.engmic.2026.100301)**  
Zhendong Zhang et al. · *Engineering Microbiology* **6**, 100301 (2026)  
`Propionate CoA-transferase`  `Candidate selection`

CEM 2.0 combined predicted <i>k</i><sub>cat</sub>/<i>K</i><sub>m</sub> with estimates of thermal stability and thermophilicity to select 16 candidates.

**[AI-Assisted Metagenomic Mining of New Dye-Decolorizing Peroxidases: Systematic Biochemical Validation and Catalytic Structural Diversity](https://doi.org/10.1021/acs.jafc.6c06672)**  
Yitong Liu et al. · *Journal of Agricultural and Food Chemistry* **74**, 28255–28267 (2026)  
`Dye-decolorizing peroxidases`  `Activity assays`

UniKP and CatPred ranked marine peroxidases in parallel. The team selected seven representatives across structural classes and detected activity in four.

**[An AI-guided framework for discovery and evolution of sulfotransferases enables efficient sulfotyrosine bioproduction](https://doi.org/10.1016/j.cej.2026.177249)**  
Pan Zhang et al. · *Chemical Engineering Journal* **540**, 177249 (2026)  
`Sulfotransferases`  `Activity assays`

The authors used predicted <i>k</i><sub>cat</sub>/<i>K</i><sub>m</sub> for tyrosine to rerank homologs from a sequence search. They compared the resulting shortlist with candidates selected by sequence similarity.

**[Development of a high-efficiency N-acetylneuraminic acid production platform through multi-pathway synergistic engineering](https://doi.org/10.1016/j.tibtech.2025.07.016)**  
Guozhen Ma et al. · *Trends in Biotechnology* **43**, 3105–3133 (2025)  
`NeuAc synthase`  `Enzyme screening`

The team used UniKP to predict <i>k</i><sub>cat</sub> during enzyme screening for N-acetylneuraminic acid production. The study also evaluated several changes to the host’s metabolism.

</details>

<details>
<summary><strong>Enzyme engineering</strong> &nbsp;·&nbsp; 7 studies &nbsp;·&nbsp; Variant selection and activity assays</summary>

**[Multidimensional Engineering of β-Glucosidase Cel1A for Enhanced Sophorose Synthesis](https://doi.org/10.1021/acs.jafc.6c10094)**  
Jiaming Liu et al. · *Journal of Agricultural and Food Chemistry* **74**, 33153–33164 (2026)  
`Cel1A β-glucosidase`  `Sophorose synthesis`

The authors combined UniKP predictions with structural and energetic analyses to evaluate Cel1A variants for sophorose synthesis.

**[Genomic prospecting and biochemical characterization of a novel thermostable 3-quinuclidinone reductase from hot spring metagenomes for efficient biocatalysis](https://doi.org/10.1128/aem.01490-26)**  
Deshuai Lou et al. · *Applied and Environmental Microbiology* **92**, e0149026 (2026)  
`3-Quinuclidinone reductase`  `Kinetic predictions`

The authors compared three redesigned reductase variants with the parent enzyme using predicted <i>k</i><sub>cat</sub>, <i>K</i><sub>m</sub>, and <i>k</i><sub>cat</sub>/<i>K</i><sub>m</sub>.

**[A multi-dimensional engineering strategy integrating computational design, self-cyclization and whole cell biocatalysis for efficient epilactose production](https://doi.org/10.1016/j.fochx.2026.104302)**  
Shengjie Sun et al. · *Food Chemistry: X* **38**, 104302 (2026)  
`Cellobiose 2-epimerase`  `Epilactose synthesis`

Predicted <i>k</i><sub>cat</sub> guided the selection of ten variants for activity assays. Other parts of the study addressed enzyme stability and whole-cell catalysis.

**[Enhancing the Promiscuous Phosphorylation Activity of Acid Phosphatase via Transition-State-Stabilization-Mediated Screening Strategy](https://doi.org/10.1021/acs.jafc.6c05476)**  
Wei Song et al. · *Journal of Agricultural and Food Chemistry* **74**, 19871–19881 (2026)  
`Acid phosphatases`  `Phosphate transfer`

UniKP provided kinetic estimates for a study of phosphotransfer activity. The authors used a separate transition-state model for their main screen.

**[Methylation of isopentenyl pyrophosphate by C-methyltransferase and optimizing irregular β-elemene yield using UniKP, an enzyme kinetic parameter prediction tool](https://doi.org/10.1111/jipb.70048)**  
Tangli Li et al. · *Journal of Integrative Plant Biology* **68**, 1103–1117 (2026)  
`Germacrene A synthase`  `Product analysis`

The authors tested how well the synthase variants shortlisted by predicted <i>k</i><sub>cat</sub>/<i>K</i><sub>m</sub> supported production of methyl β-elemene.

**[Enhancing Lactulose Production by An Engineered Escherichia coli via Enzymatic Modification and Compartmentalization](https://doi.org/10.1021/acs.jafc.5c04270)**  
Meihereayi Mutailifu et al. · *Journal of Agricultural and Food Chemistry* **73**, 18876–18888 (2025)  
`Cellobiose 2-epimerase`  `Lactulose synthesis`

UniKP predictions informed the design of enzyme variants. The study combined this analysis with directed evolution and enzyme compartmentalization.

**[Efficient Synthesis of γ-Aminobutyric Acid from Monosodium Glutamate Using an Engineered Glutamate Decarboxylase Active at a Neutral pH](https://doi.org/10.3390/catal14120905)**  
Lulu Miao et al. · *Catalysts* **14**, 905 (2024)  
`Glutamate decarboxylase`  `GABA synthesis`

UniKP and DLKcat supplied <i>k</i><sub>cat</sub> predictions for variants tested at neutral pH. Separate models assessed stability and fitness.

</details>

<details>
<summary><strong>Metabolic engineering</strong> &nbsp;·&nbsp; 3 studies &nbsp;·&nbsp; Pathway comparisons and branch points</summary>

**[De novo biosynthesis of meroterpenoid grifolic acid in Yarrowia lipolytica](https://doi.org/10.1016/j.synbio.2026.10.015)**  
Yuxiang Hong et al. · *Synthetic and Systems Biotechnology* **20**, 1–11 (2027) · Online in 2026  
`Prenyltransferases`  `Grifolic acid`

The authors used UniKP and CataPro predictions alongside molecular docking to compare prenyltransferases for a pathway in *Yarrowia lipolytica*.

**[Engineering amino acid-derived malonyl-CoA pathways to boost polyketide production in Yarrowia lipolytica](https://doi.org/10.1016/j.ymben.2025.11.015)**  
Jinpeng Wang et al. · *Metabolic Engineering* **94**, 99–109 (2026)  
`Malonyl-CoA`  `Pathway comparison`

The team compared routes from two amino acids using predicted <i>K</i><sub>m</sub> and <i>k</i><sub>cat</sub>/<i>K</i><sub>m</sub> alongside published kinetic measurements. The [author manuscript](https://doi.org/10.1101/2025.08.03.668335) lists the estimates in Table 2.

**[Genome-scale Metabolic Modeling Guided Escherichia coli Engineering for De Novo Biosynthesis of Chrysanthemic Acid](https://doi.org/10.1002/advs.202512736)**  
Jiangpeng Yu et al. · *Advanced Science* **13**, e12736 (2026)  
`Chrysanthemic acid`  `Flux analysis`

The researchers combined predicted <i>k</i><sub>cat</sub> and <i>K</i><sub>m</sub> with a metabolic model to compare competing reactions. Experiments supported the role of *ispA* as a key branch point.

</details>

<details>
<summary><strong>Systems biology</strong> &nbsp;·&nbsp; 2 studies &nbsp;·&nbsp; Genome-scale models and network comparisons</summary>

**[Systematically exploring yeast metabolism through retrobiosynthesis and deep learning](https://doi.org/10.1038/s41929-026-01523-w)**  
Ke Wu et al. · *Nature Catalysis* **9**, 434–447 (2026)  
`Yeast-MetaTwin`  `Network comparison`

The authors compared <i>k</i><sub>cat</sub> and <i>K</i><sub>m</sub> distributions across known and proposed reactions using several predictors, including UniKP. [Analysis code](https://github.com/LiLabTsinghua/Yeast-MetaTwin)

**[EMMAi: fast enzyme-allocation constraints in GEMs for improved biomass prediction across carbon sources](https://doi.org/10.1101/2025.05.01.651607)**  
Juan P. Molina Ortiz et al. · *bioRxiv* (2025) · **Preprint**  
`EMMAi`  `Biomass prediction`

EMMAi used UniKP estimates of <i>k</i><sub>cat</sub> to constrain enzyme allocation in genome-scale models. The authors evaluated biomass predictions across carbon sources.

</details>

### Beyond applications

These **9 papers** cover software integration, model evaluation, and reviews. They are separate from the 16 application studies.

<details>
<summary><strong>Method development and software integration</strong> &nbsp;·&nbsp; 2 papers</summary>

**[EnzGFM](https://doi.org/10.1038/s41467-026-75283-3)** · Chong Wang et al. · *Nature Communications* **17**, 8760 (2026)  
The team replaced the protein sequence encoder while keeping UniKP’s downstream architecture fixed to evaluate <i>K</i><sub>m</sub> prediction.

**[Open Enzyme Database](https://doi.org/10.1093/nar/gkaf1082)** · Le Yuan et al. · *Nucleic Acids Research* **54**, D643–D651 (2026)  
The database integrates UniKP with DLKcat and CatPred and shows predictions alongside distributions of experimental measurements.

</details>

<details>
<summary><strong>Benchmarks and experimental comparisons</strong> &nbsp;·&nbsp; 5 papers</summary>

**[Prospective variant screening](https://doi.org/10.1021/acs.jcim.6c01200)** · Zishuo Zeng et al. · *Journal of Chemical Information and Modeling* **66**, 14038–14052 (2026)  
In a prospective test of 150 variants, UniKP-guided selection performed worse than random selection in this experiment.

**[KinForm](https://doi.org/10.1038/s41540-026-00692-5)** · Saleh Alwer & Ronan M. T. Fleming · *npj Systems Biology and Applications* **12**, 71 (2026)  
The authors varied the source of <i>k</i><sub>cat</sub> estimates, including UniKP, to measure how that choice affected predictions from enzyme-constrained metabolic models.

**[CataPro](https://doi.org/10.1038/s41467-025-58038-4)** · Zechen Wang et al. · *Nature Communications* **16**, 2736 (2025)  
The study compared UniKP and CataPro under different data splits and reused experimental datasets from the original UniKP study.

**[CatPred](https://doi.org/10.1038/s41467-025-57215-9)** · Veda Sheersh Boorla & Costas D. Maranas · *Nature Communications* **16**, 2072 (2025)  
The team retrained UniKP and DLKcat on CatPred-DB to compare predictions on the same data.

**[Enzyme-constrained modeling](https://doi.org/10.1038/s41467-024-54897-5)** · Xiongying Yan et al. · *Nature Communications* **15**, 10441 (2024)  
The authors compared four sources of <i>k</i><sub>cat</sub>, including UniKP. They chose AutoPACMEN for the final metabolic model.

</details>

<details>
<summary><strong>Reviews and perspectives</strong> &nbsp;·&nbsp; 2 papers</summary>

**[Representations and regression](https://doi.org/10.1093/bib/bbag533)** · Rui Zhou et al. · *Briefings in Bioinformatics* **27**, bbag533 (2026)  
This review compares how models encode enzymes and substrates and discusses the regression strategy used in UniKP.

**[Environmental conditions](https://doi.org/10.1021/acs.jcim.5c02428)** · Ali Malli et al. · *Journal of Chemical Information and Modeling* **66**, 42–60 (2026)  
This review examines how EF-UniKP accounts for pH and temperature and how dataset composition affects reported performance.

</details>

### Community and contributions

**Have you used UniKP?** We welcome pull requests with a DOI or preprint link, a sentence describing how the predictions informed your study, and a reference to the relevant figure, table, or methods section.

For research collaborations, please [contact the UniKP team](mailto:yuhanid147@gmail.com). If you use UniKP in a publication, please cite the [original paper by Yu et al.](https://doi.org/10.1038/s41467-023-44113-1) (2023).


# Demo-Preview

- **For users who want to know what to expect in this project, as follows:**

  - (1). Out the *k*<sub>cat</sub> values given protein sequences and substrate structures.
  - (2). Out the *K*<sub>m</sub> values given protein sequences and substrate structures.
  - (3). Out the *k*<sub>cat</sub> / *K*<sub>m</sub> values given protein sequences and substrate structures.

|Input_v1|Input_v2|Model|Output|
|--|--|--|--|
| MSELMKLSAV...MAQR | CC(O)O | UniKP for *k*<sub>cat</sub> | 2.75 s<sup>-1</sup> |
| MSELMKLSAV...MAQR | CC(O)O | UniKP for *K*<sub>m</sub> |  0.36 mM |
| MSELMKLSAV...MAQR | CC(O)O | UniKP for *k*<sub>cat</sub> / *K*<sub>m</sub> |  9.51 s<sup>-1</sup> * mM<sup>-1</sup> |

# Table of contents

<!-- After you have introduced your project, it is a good idea to add a **Table of contents** or **TOC** as **cool** people say it. This would make it easier for people to navigate through your README and find exactly what they are looking for.

Here is a sample TOC(*wow! such cool!*) that is actually the TOC for this README. -->

- [UniKP](#unikp)
- [Demo-Preview](#demo-preview)
- [Table of contents](#table-of-contents)
- [Prerequisites](#prerequisites)
- [Usage](#usage)
- [Development](#development)
- [Contribute](#contribute)
    - [Sponsor](#sponsor)
    - [Adding new features or fixing bugs](#adding-new-features-or-fixing-bugs)
- [License](#license)
- [Footer](#footer)

# Prerequisites
[(Back to top)](#table-of-contents)

Notice:
- You need download pretrained protein language modoel *ProtT5-XL-UniRef50* to generate enzyme representation, the link is provided on [ProtT5-XL-U50](https://zenodo.org/records/4644188).
- You also need download model *UniKP* for ***k*<sub>cat</sub>, *K*<sub>m</sub>** and ***k*<sub>cat</sub> / *K*<sub>m</sub>** to predict corresponding kinetic parameters, the link is provided on [UniKP_model](https://huggingface.co/HanselYu/UniKP/tree/main).

**Place these two downloaded models in the UniKP directory.**

- We have included pretrained molecular language modoel *SMILES Transformer* in this repository to generate substrate representation, the link is also provided on [SMILES Transformer](https://github.com/DSPsleeporg/smiles-transformer).

<!-- *You might have noticed the **Back to top** button(if not, please notice, it's right there!). This is a good idea because it makes your README **easy to navigate.*** 

The first one should be how to install(how to generally use your project or set-up for editing in their machine).

This should give the users a concrete idea with instructions on how they can use your project repo with all the steps.

Following this steps, **they should be able to run this in their device.**

A method I use is after completing the README, I go through the instructions from scratch and check if it is working. -->

<!-- Here is a sample instruction:

To use this project, first clone the repo on your device using the command below:

```git init```

```git clone https://github.com/navendu-pottekkat/nsfw-filter.git``` -->

# Usage
[(Back to top)](#table-of-contents)
- **For users who want to use the deep learning model for prediction, please run these command lines at the terminal:**
  - (1). Download the UniKP package
  
         git clone https://github.com/Luo-SynBioLab/UniKP
  
  - (2). Create and activate enviroment
  
         conda create -n Uni_test python=3.7
         conda activate Uni_test

  - (3). Download required Python package
         
         cd UniKP
         pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu113
         pip install -r requirements.txt   

- Example for how to predict enzyme kinetic parameters from enzyme sequences and substrate structures by language model, UniKP:

**All predicted values have been logarithmically transformed with a base of 10. Remember to revert the transformation.**

```
import torch
from build_vocab import WordVocab
from pretrain_trfm import TrfmSeq2seq
from utils import split
# build_vocab, pretrain_trfm, utils packages are from SMILES Transformer
from transformers import T5EncoderModel, T5Tokenizer
# transformers package is from ProtTrans
import re
import gc
import numpy as np
import pandas as pd
import pickle
import math


def smiles_to_vec(Smiles):
    pad_index = 0
    unk_index = 1
    eos_index = 2
    sos_index = 3
    mask_index = 4
    vocab = WordVocab.load_vocab('vocab.pkl')
    def get_inputs(sm):
        seq_len = 220
        sm = sm.split()
        if len(sm)>218:
            print('SMILES is too long ({:d})'.format(len(sm)))
            sm = sm[:109]+sm[-109:]
        ids = [vocab.stoi.get(token, unk_index) for token in sm]
        ids = [sos_index] + ids + [eos_index]
        seg = [1]*len(ids)
        padding = [pad_index]*(seq_len - len(ids))
        ids.extend(padding), seg.extend(padding)
        return ids, seg
    def get_array(smiles):
        x_id, x_seg = [], []
        for sm in smiles:
            a,b = get_inputs(sm)
            x_id.append(a)
            x_seg.append(b)
        return torch.tensor(x_id), torch.tensor(x_seg)
    trfm = TrfmSeq2seq(len(vocab), 256, len(vocab), 4)
    trfm.load_state_dict(torch.load('trfm_12_23000.pkl'))
    trfm.eval()
    x_split = [split(sm) for sm in Smiles]
    xid, xseg = get_array(x_split)
    X = trfm.encode(torch.t(xid))
    return X


def Seq_to_vec(Sequence):
    for i in range(len(Sequence)):
        if len(Sequence[i]) > 1000:
            Sequence[i] = Sequence[i][:500] + Sequence[i][-500:]
    sequences_Example = []
    for i in range(len(Sequence)):
        zj = ''
        for j in range(len(Sequence[i]) - 1):
            zj += Sequence[i][j] + ' '
        zj += Sequence[i][-1]
        sequences_Example.append(zj)
    ###### you should place downloaded model into this directory.
    tokenizer = T5Tokenizer.from_pretrained("prot_t5_xl_uniref50", do_lower_case=False)
    model = T5EncoderModel.from_pretrained("prot_t5_xl_uniref50")
    gc.collect()
    print(torch.cuda.is_available())
    # 'cuda:0' if torch.cuda.is_available() else
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model = model.eval()
    features = []
    for i in range(len(sequences_Example)):
        print('For sequence ', str(i+1))
        sequences_Example_i = sequences_Example[i]
        sequences_Example_i = [re.sub(r"[UZOB]", "X", sequences_Example_i)]
        ids = tokenizer.batch_encode_plus(sequences_Example_i, add_special_tokens=True, padding=True)
        input_ids = torch.tensor(ids['input_ids']).to(device)
        attention_mask = torch.tensor(ids['attention_mask']).to(device)
        with torch.no_grad():
            embedding = model(input_ids=input_ids, attention_mask=attention_mask)
        embedding = embedding.last_hidden_state.cpu().numpy()
        for seq_num in range(len(embedding)):
            seq_len = (attention_mask[seq_num] == 1).sum()
            seq_emd = embedding[seq_num][:seq_len - 1]
            features.append(seq_emd)
    features_normalize = np.zeros([len(features), len(features[0][0])], dtype=float)
    for i in range(len(features)):
        for k in range(len(features[0][0])):
            for j in range(len(features[i])):
                features_normalize[i][k] += features[i][j][k]
            features_normalize[i][k] /= len(features[i])
    return features_normalize


if __name__ == '__main__':
    sequences = ['MEDIPDTSRPPLKYVKGIPLIKYFAEALESLQDFQAQPDDLLISTYPKSGTTWVSEILDMIYQDGDVEKCRRAPVFIRVPFLEFKA'
                 'PGIPTGLEVLKDTPAPRLIKTHLPLALLPQTLLDQKVKVVYVARNAKDVAVSYYHFYRMAKVHPDPDTWDSFLEKFMAGEVSYGSW'
                 'YQHVQEWWELSHTHPVLYLFYEDMKENPKREIQKILKFVGRSLPEETVDLIVQHTSFKEMKNNSMANYTTLSPDIMDHSISAFMRK'
                 'GISGDWKTTFTVAQNERFDADYAKKMEGCGLSFRTQL']
    Smiles = ['OC1=CC=C(C[C@@H](C(O)=O)N)C=C1']
    seq_vec = Seq_to_vec(sequences)
    smiles_vec = smiles_to_vec(Smiles)
    fused_vector = np.concatenate((smiles_vec, seq_vec), axis=1)

    ###### you should place downloaded model into this directory.
    # For kcat
    with open('UniKP/UniKP for kcat.pkl', "rb") as f:
        model = pickle.load(f)
    # For Km
    # with open('UniKP/UniKP for Km.pkl', "rb") as f:
    #     model = pickle.load(f)
    # For kcat/Km
    # with open('UniKP/UniKP for kcat_Km.pkl', "rb") as f:
    #     model = pickle.load(f)
    
    Pre_label = model.predict(fused_vector)
    Pre_label_pow = [math.pow(10, Pre_label[i]) for i in range(len(Pre_label))]
    print(len(Pre_label_pow))
    res = pd.DataFrame({'sequences': sequences, 'Smiles': Smiles, 'Pre_label': Pre_label_pow})
    res.to_excel('Kinetic_parameters_predicted_label.xlsx')
```

<!-- This is optional and it is used to give the user info on how to use the project after installation. This could be added in the Installation section also. -->

# Development
[(Back to top)](#table-of-contents)

<!-- This is the place where you give instructions to developers on how to modify the code.

You could give **instructions in depth** of **how the code works** and how everything is put together.

You could also give specific instructions to how they can setup their development environment.

Ideally, you should keep the README simple. If you need to add more complex explanations, use a wiki. Check out [this wiki](https://github.com/navendu-pottekkat/nsfw-filter/wiki) for inspiration. -->

# Contribute
[(Back to top)](#table-of-contents)

 * <b>Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences, Shenzhen 518055, China:</b><br/>
 
| Han Yu       |      Huaxiang Deng  |  Jiahui He| Jay D. Keasling | Xiaozhou Luo |
|:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:|
<!-- | <img width=120/ src="https://github.com/agemagician/ProtTrans/blob/master/images/ElnaggarAhmend.jpg?raw=true"> | <img width=120/ src="https://github.com/agemagician/ProtTrans/blob/master/images/MichaelHeinzinger-2.jpg?raw=true"> | <img width=120/ src="https://github.com/agemagician/ProtTrans/blob/master/images/christiandallago.png?raw=true"> | <img width=120/ src="https://github.com/agemagician/ProtTrans/blob/master/images/female.png?raw=true"> | <img width=120/ src="https://github.com/agemagician/ProtTrans/blob/master/images/B.Rost.jpg?raw=true"> | -->

<!-- This is where you can let people know how they can **contribute** to your project. Some of the ways are given below.

Also this shows how you can add subsections within a section. -->

### Sponsor
[(Back to top)](#table-of-contents)

We would like to acknowledge the support from National Key R&D Program of China (2018YFA0903200), National Natural Science Foundation of China (32071421), Guangdong Basic and Applied Basic Research Foundation (2021B1515020049), Shenzhen Science and Technology Program (ZDSYS20210623091810032 and JCYJ20220531100207017), and Shenzhen Institute of Synthetic Biology Scientific Research Program (ZTXM20203001).

<!-- Your project is gaining traction and it is being used by thousands of people(***with this README there will be even more***). Now it would be a good time to look for people or organisations to sponsor your project. This could be because you are not generating any revenue from your project and you require money for keeping the project alive.

You could add how people can sponsor your project in this section. Add your patreon or GitHub sponsor link here for easy access.

A good idea is to also display the sponsors with their organisation logos or badges to show them your love!(*Someday I will get a sponsor and I can show my love*) -->

### Adding new features or fixing bugs
[(Back to top)](#table-of-contents)

<!-- This is to give people an idea how they can raise issues or feature requests in your projects. 

You could also give guidelines for submitting and issue or a pull request to your project.

Personally and by standard, you should use a [issue template](https://github.com/navendu-pottekkat/nsfw-filter/blob/master/ISSUE_TEMPLATE.md) and a [pull request template](https://github.com/navendu-pottekkat/nsfw-filter/blob/master/PULL_REQ_TEMPLATE.md)(click for examples) so that when a user opens a new issue they could easily format it as per your project guidelines.

You could also add contact details for people to get in touch with you regarding your project. -->

# License
[(Back to top)](#table-of-contents)

<!-- Adding the license to README is a good practice so that people can easily refer to it.

Make sure you have added a LICENSE file in your project folder. **Shortcut:** Click add new file in your root of your repo in GitHub > Set file name to LICENSE > GitHub shows LICENSE templates > Choose the one that best suits your project!

I personally add the name of the license and provide a link to it like below. -->

[GNU General Public License version 3](https://opensource.org/licenses/GPL-3.0)

# Footer
[(Back to top)](#table-of-contents)

If you use this code or our models for your publication, please cite the original paper:

Yu, H., Deng, H., He, J. et al. UniKP: a unified framework for the prediction of enzyme kinetic parameters. Nat Commun 14, 8211 (2023). [https://doi.org/10.1038/s41467-023-44113-1]

The preprint version:

Han Yu, Huaxiang Deng, Jiahui He et al. Highly accurate enzyme turnover number prediction and enzyme engineering with PreKcat, 18 May 2023, PREPRINT (Version 1) available at Research Square [https://doi.org/10.21203/rs.3.rs-2749688/v1]

<!-- Let's also add a footer because I love footers and also you **can** use this to convey important info.

Let's make it an image because by now you have realised that multimedia in images == cool(*please notice the subtle programming joke). -->
<!-- 
Leave a star in GitHub, give a clap in Medium and share this guide if you found this helpful. -->

<!-- Add the footer here -->

<!-- ![Footer](https://github.com/navendu-pottekkat/awesome-readme/blob/master/fooooooter.png) -->
