import argparse
import os
from glob import glob

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from utils import convert_distance_to_adjacency


def get_args():
    parser = argparse.ArgumentParser(
        description="Compute distance matrix from SNP matrix"
    )
    parser.add_argument(
        "--vcf_files",
        type=str,
        help="Snippy snps.tab paths with comma-separated format",
    )
    parser.add_argument(
        "--vcf_dir",
        type=str,
        help="Directory containing one <isolate>/snps.tab per isolate",
    )
    parser.add_argument(
        "--keep_proportion", type=float, help="Proportion of edges to keep"
    )
    parser.add_argument(
        "--out_fp", type=str, help="Output file path for distance matrix"
    )
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    dfs = []

    if args.vcf_dir:
        vcf_files = sorted(glob(os.path.join(args.vcf_dir, "*", "snps.tab")))
    elif args.vcf_files:
        vcf_files = args.vcf_files.split(",")
    else:
        raise ValueError("Provide either --vcf_dir or --vcf_files")
    if not vcf_files:
        raise ValueError("No Snippy snps.tab files found")

    for vcf_file in vcf_files:
        header = pd.read_csv(vcf_file, sep="\t", nrows=0).columns
        locus_columns = ["CHROM", "POS"] if "CHROM" in header else ["POS"]
        tmp_df = pd.read_csv(
            vcf_file,
            header=0,
            sep="\t",
            usecols=[*locus_columns, "ALT", "EFFECT"],
            dtype={"CHROM": str, "POS": "int64", "ALT": str, "EFFECT": str},
        )
        isolate_id = os.path.basename(os.path.dirname(vcf_file))

        # Remove synonymous SNPs in the EFFECTs columns
        tmp_df = tmp_df[
            ~tmp_df["EFFECT"].str.contains("synonymous_variant", na=False)
        ].reset_index(drop=True)
        tmp_df["isolate_id"] = isolate_id
        tmp_df["ALT"] = tmp_df["ALT"].astype(str)
        tmp_df.drop(columns=["EFFECT"], inplace=True)
        if "CHROM" not in tmp_df.columns:
            tmp_df["CHROM"] = ""
        dfs.append(tmp_df)

    snp_df = pd.concat(dfs, axis=0, ignore_index=True)
    # A site can have multiple rows (e.g. overlapping annotations or alternate
    # alleles). Preserve the set of observed alleles instead of failing pivot().
    locus_cols = ["CHROM", "POS"]
    grouped = (
        snp_df.groupby(["isolate_id", *locus_cols], sort=False)["ALT"]
        .agg(lambda values: ",".join(sorted(set(values.astype(str)))))
        .reset_index()
    )

    isolate_ids = sorted(os.path.basename(os.path.dirname(path)) for path in vcf_files)
    isolate_to_row = {isolate_id: row for row, isolate_id in enumerate(isolate_ids)}
    row_loci = grouped[locus_cols].apply(tuple, axis=1)
    locus_values = list(dict.fromkeys(row_loci.tolist()))
    locus_to_col = {locus: col for col, locus in enumerate(locus_values)}
    allele_values = list(dict.fromkeys(zip(row_loci.tolist(), grouped["ALT"].tolist())))
    allele_to_col = {allele: col for col, allele in enumerate(allele_values)}

    n_isolates = len(isolate_ids)
    nonref_rows = grouped["isolate_id"].map(isolate_to_row).to_numpy()
    nonref_cols = np.fromiter(
        (locus_to_col[locus] for locus in row_loci), dtype=np.int64, count=len(grouped)
    )
    allele_cols = np.fromiter(
        (allele_to_col[(locus, alt)] for locus, alt in zip(row_loci, grouped["ALT"])),
        dtype=np.int64,
        count=len(grouped),
    )

    # Hamming distance treats an absent call as reference. With B marking any
    # non-reference call and A marking each specific alternate allele,
    # d(i,j) = variants(i) + variants(j) - B_i·B_j - A_i·A_j.
    # This avoids a potentially huge dense isolate-by-site string table.
    nonref = csr_matrix(
        (np.ones(len(grouped), dtype=np.int32), (nonref_rows, nonref_cols)),
        shape=(n_isolates, len(locus_values)),
        dtype=np.int32,
    )
    allele = csr_matrix(
        (np.ones(len(grouped), dtype=np.int32), (nonref_rows, allele_cols)),
        shape=(n_isolates, len(allele_values)),
        dtype=np.int32,
    )
    row_variant_counts = np.asarray(nonref.sum(axis=1)).ravel()
    dist_array = (
        row_variant_counts[:, None]
        + row_variant_counts[None, :]
        - (nonref @ nonref.T).toarray()
        - (allele @ allele.T).toarray()
    )
    dist_matrix_df = pd.DataFrame(dist_array, index=isolate_ids, columns=isolate_ids)

    convert_distance_to_adjacency(
        dist_matrix_df, keep_proportion=args.keep_proportion
    ).to_csv(args.out_fp)


if __name__ == "__main__":
    main()
