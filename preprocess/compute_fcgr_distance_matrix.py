import argparse
import collections
import glob
import math
import os

import numpy as np
import pandas as pd
import scipy.spatial as spatial
from Bio import SeqIO

from utils import convert_distance_to_adjacency


def fcgr_transformation(sequence, k, max_kmers=0):
    """
    Chaos game representation
    Credit to https://towardsdatascience.com/chaos-game-representation-of-a-genetic-sequence-4681f1a67e14
    """

    seq = sequence.upper()

    kmer_count = collections.defaultdict(int)
    for i in range(len(seq) - (k - 1)):
        tmp_seq = seq[i : i + k]
        if not (("N" in tmp_seq) or ("-" in tmp_seq)):
            kmer_count[tmp_seq] += 1

    probabilities = collections.defaultdict(float)
    N = len(seq)
    for key, value in kmer_count.items():
        if max_kmers > 0:
            probabilities[key] = float(value) / max_kmers
        else:
            probabilities[key] = float(value) / (N - k + 1)

    array_size = int(math.sqrt(4**k))
    chaos = []
    for i in range(array_size):
        chaos.append([0] * array_size)
    maxx = array_size
    maxy = array_size
    posx = 1
    posy = 1

    for key, value in probabilities.items():
        for char in key:
            if char == "G":
                posx += maxx / 2
            elif char == "C":
                posy += maxy / 2
            elif char == "T":
                posx += maxx / 2
                posy += maxy / 2
            maxx = maxx / 2
            maxy /= 2
        chaos[int(posy - 1)][int(posx - 1)] = value
        maxx = array_size
        maxy: int = array_size
        posx = 1
        posy = 1

    return chaos


def get_args():
    parser = argparse.ArgumentParser(
        description="Compute distance matrix from FCGR features"
    )
    parser.add_argument("--aligned_assembly_files", type=str, help="Comma-separated aligned FASTA paths")
    parser.add_argument(
        "--aligned_assembly_dir",
        type=str,
        help="Directory containing one <isolate>/snps.aligned.fa per isolate",
    )
    parser.add_argument("--position_file", type=str, help="AMR gene position file path")
    parser.add_argument("--kmer_size", type=int, help="k-mer size for FCGR computation")
    parser.add_argument(
        "--contig_id", type=str, help="Contig ID to extract from assembly"
    )
    parser.add_argument(
        "--keep_proportion", type=float, help="Proportion of edges to keep"
    )
    parser.add_argument(
        "--output", type=str, help="Output file path for distance matrix"
    )
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    positions = pd.read_csv(args.position_file, header=0)
    k = args.kmer_size
    max_kmers = np.max(positions["end"] - positions["start"] - k + 2)

    ids = []
    if args.aligned_assembly_dir:
        aligned_assembly_files = sorted(
            glob.glob(os.path.join(args.aligned_assembly_dir, "*", "snps.aligned.fa"))
        )
    elif args.aligned_assembly_files:
        aligned_assembly_files = args.aligned_assembly_files.split(",")
    else:
        raise ValueError("Provide either --aligned_assembly_dir or --aligned_assembly_files")
    if not aligned_assembly_files:
        raise ValueError("No aligned FASTA files found")

    features_per_gene = 4**k
    feat_table = np.empty(
        (len(aligned_assembly_files), len(positions) * features_per_gene),
        dtype=np.float32,
    )

    for assembly_idx, assembly_file in enumerate(aligned_assembly_files):
        isolate_id = os.path.basename(os.path.dirname(assembly_file))
        ids.append(isolate_id)
        sequences = np.empty((len(positions), features_per_gene), dtype=np.float32)

        # Change to SeqIO.parse if multiple sequences in a file
        records = SeqIO.parse(assembly_file, "fasta")

        curr_record = next((record for record in records if record.id == args.contig_id), None)
        if curr_record is None:
            raise ValueError(
                f"Contig {args.contig_id!r} not found in {assembly_file}; "
                "check the reference and contig ID"
            )

        for gene_idx, (_, row) in enumerate(positions.iterrows()):
            start_pos = row["start"]
            end_pos = row["end"]
            tmp_seq = curr_record.seq[start_pos - 1 : end_pos].__str__().strip().upper()
            chaos_seq = fcgr_transformation(tmp_seq, k, max_kmers=max_kmers)
            sequences[gene_idx] = np.asarray(chaos_seq, dtype=np.float32).reshape(-1)

        feat_table[assembly_idx] = sequences.reshape(-1)

    # Compute pairwise Euclidean distances without cdist's float64 copies of
    # both large FCGR feature tables (which can require several extra GiB).
    # The Gram-matrix identity keeps the temporary storage to an N x N matrix.
    squared_norms = np.einsum("ij,ij->i", feat_table, feat_table, dtype=np.float64)
    squared_distances = (
        squared_norms[:, None]
        + squared_norms[None, :]
        - 2.0 * (feat_table @ feat_table.T)
    )
    np.maximum(squared_distances, 0, out=squared_distances)
    dist_array = np.sqrt(squared_distances)

    dist_matrix_df = pd.DataFrame(dist_array, index=ids, columns=ids)

    convert_distance_to_adjacency(
        dist_matrix_df, keep_proportion=args.keep_proportion
    ).to_csv(args.output)


if __name__ == "__main__":
    main()
