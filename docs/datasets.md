# Data sources and use

DeepGDel includes one pretrained model per dataset, along with the protein, metabolite and label tables derived from the [original DeepGDel data](https://github.com/MetNetComp/DeepGDel/tree/937ba8296acb545b506c802f2070a4b747dfa0d4/Data). The loader reads the compressed tables directly. The toy example uses synthetic IDs and labels.

| Input | Source | Interpretation |
| --- | --- | --- |
| Protein sequences | [KEGG](https://www.genome.jp/kegg/) | Gene ID and amino acid sequence |
| Metabolite strings | [MetaNetX](https://www.metanetx.org/) | Target metabolite ID and SMILES |
| Strategy labels | [MetNetComp](https://metnetcomp.github.io/database1/indexFiles/index.html) | In the source column `Deleted`, 0 denotes deletion and 1 denotes retention |

The MIT License covers the software. The data and the overview figure by Ziwei Yang and Takeyuki Tamura retain their respective source terms.

## Using the pretrained models

The pretrained models were trained on subsets of the bundled targets. For independent evaluation, use held-out targets and check for repeated structures. The model uses protein sequences and SMILES, so identical inputs receive the same score across compartments.

## Dataset notes

| Dataset | Structure and sequence notes |
| --- | --- |
| e_coli_core | The 41 metabolite structures were reviewed. Gene `s0001` has a placeholder protein sequence. |
| iMM904 | Structures were updated for ribose phosphate, mitochondrial leucine and four lysine entries. The 28 unresolved entries retain their original strings. |
| iML1515 | Fumarate uses the trans configuration and its annotated charge state. The 180 entries with unresolved annotations or structure checks retain their original strings, including 18 single-character `c` placeholders. |
