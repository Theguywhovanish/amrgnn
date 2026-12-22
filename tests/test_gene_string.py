"""Algorithm fixtures only: these tests are NOT real-genome pilot evidence."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from gene_string.common import parse_mic,genome_info,save_json,Blocked,write_table,digest,verify_checksums
from gene_string.models import SharedGeneGNN,interval_loss
from gene_string.train import mic_metrics
from gene_string.annotation import normalize,cds_mapping

def mapping_manifest(out,cfg,folders,links):
    save_json(out/"source_manifest.json",{"fixture_only":True})
    for folder in folders:
        (folder/"annotation").mkdir(exist_ok=True)
        (folder/"annotation/annotation.faa").write_text(">fixture\nMAAA\n")
        (folder/"cds_mapping.tsv").write_text("fixture\n")
    annotations={str(f/p):digest(f/p) for f in folders
        for p in ["gene_calls.tsv","cds_mapping.tsv","annotation/annotation.faa"]}
    save_json(out/"mapping_manifest.json",dict(reference_checksums={str(links):digest(links)},
        annotation_checksums=annotations,source_manifest_sha256=digest(out/"source_manifest.json"),
        config=cfg["string"],thresholds=cfg["thresholds"],
        protein_mapping_sha256=digest(out/"protein_string_mapping.tsv")))

class GeneStringTests(unittest.TestCase):
    def test_mic_censoring_and_invalid(self):
        for op in [">",">=","<","<=","="]:
            row=parse_mic(op+"32")
            self.assertEqual(row["operator"],op)
            self.assertEqual(row["log2_bound"],5)
        self.assertEqual(parse_mic("≤1")["operator"],"<=")
        self.assertEqual(parse_mic(">16/8")["label_status"],"unsupported_combination_mic")
        for value in ["0","nan","Predicted MIC"]:
            self.assertEqual(parse_mic(value)["label_status"],"invalid_or_missing")

    def test_sequence_duplicates_ignore_headers_and_order(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            a,b=Path(d)/"a.fna",Path(d)/"b.fna"
            a.write_text(">a\nAACCGG\n>b\nTTAA\n")
            b.write_text(">new\nttaa\n>other\naaccgg\n")
            x,y=genome_info(a),genome_info(b)
            self.assertEqual(x["sequence_sha256"],y["sequence_sha256"])
            self.assertNotEqual(x["sha256"],y["sha256"])

    def test_bad_fasta_is_not_zero_presence(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p=Path(d)/"bad.fna";p.write_text(">a\nACGTZ\n")
            with self.assertRaises(ValueError):
                genome_info(p)

    def test_immutable_split_guard(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p=Path(d)/"split.json"
            save_json(p,{"train":["001"]},immutable=True)
            with self.assertRaises(Blocked):
                save_json(p,{"test":["001"]},immutable=True)

    def test_masked_censored_loss_and_gradient(self):
        pred=torch.tensor([[2.,4.,0.,999.]],requires_grad=True)
        bounds=torch.tensor([[1.,3.,1.,0.]])
        codes=torch.tensor([[0,-1,1,0]])
        mask=torch.tensor([[True,True,True,False]])
        loss=interval_loss(pred,bounds,codes,mask)
        self.assertAlmostEqual(loss.item(),1.)
        loss.backward()
        self.assertEqual(pred.grad[0,3].item(),0.)
        self.assertLess(pred.grad[0,2].item(),0.)
        self.assertGreater(pred.grad[0,1].item(),0.)

    def test_no_labels_rejected(self):
        with self.assertRaises(ValueError):
            interval_loss(torch.zeros(1,2),torch.zeros(1,2),torch.zeros(1,2),
                          torch.zeros(1,2,dtype=torch.bool))

    def test_shared_graph_batch_order_and_backward(self):
        torch.manual_seed(222)
        edges=torch.tensor([[0,1],[1,0]])
        model=SharedGeneGNN(3,edges,torch.tensor([.8,.8]),hidden=8,dropout=0)
        x=torch.tensor([[[1.],[0.],[1.]],[[0.],[1.],[0.]]])
        model.eval()
        out=model(x)
        self.assertTrue(torch.allclose(model(x.flip(0)),out.flip(0),atol=1e-6))
        self.assertTrue(torch.allclose(model(x[:1]),out[:1],atol=1e-6))
        out.square().sum().backward()
        self.assertIsNotNone(model.layers[0].weight.grad)
        self.assertTrue(torch.isfinite(model.layers[0].weight.grad).all())

    def test_missing_presence_rejected_and_isolated_graph_supported(self):
        model=SharedGeneGNN(2,torch.empty(2,0,dtype=torch.long),torch.empty(0),hidden=8,dropout=0)
        self.assertEqual(tuple(model(torch.zeros(1,2,1)).shape),(1,8))
        with self.assertRaises(ValueError):
            model(torch.full((1,2,1),float("nan")))

    def test_metrics_do_not_score_censored_bounds_as_exact(self):
        rows=mic_metrics(np.array([[5.,4.]]),np.array([[5.,4.]]),
            np.array([[">","="]]),np.array([[True,True]]),["censored","exact"])
        self.assertIsNone(rows[0]["mae_log2_exact"])
        self.assertEqual(rows[0]["censored_bound_violation_rate"],1.)
        self.assertEqual(rows[1]["essential_agreement_exact"],1.)

    def test_gff_and_protein_alignment(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            f=Path(d)/"x.faa";g=Path(d)/"x.gff"
            f.write_text(">CDS001\nMAAA\n")
            g.write_text("##gff-version 3\nc1\tProkka\tCDS\t1\t12\t.\t+\t0\tID=CDS001;locus_tag=CDS001\n")
            rows=cds_mapping(g,f)
            self.assertEqual(rows[0]["local_gene_id"],"CDS001")
            self.assertEqual(rows[0]["end"],12)
            f.write_text(">MISMATCH\nMAAA\n")
            with self.assertRaises(Blocked):
                cds_mapping(g,f)

    def test_two_tools_one_cds_preserves_both_evidence(self):
        from gene_string.common import read_table
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p=Path(d)
            fields=["Protein identifier","Contig id","Start","Stop","Strand","Gene symbol",
                    "Element type","Element subtype","Method","Accession of closest sequence",
                    "% Identity to reference","% Coverage of reference"]
            row=dict(zip(fields,["CDS001","c1","1","12","+","geneA","AMR","AMR","ALLELE","ACC1","100","100"]))
            write_table(p/"amrfinder.tsv",[row],fields)
            abfields=["SEQUENCE","START","END","STRAND","GENE","ACCESSION","%IDENTITY","%COVERAGE"]
            write_table(p/"abricate_ncbi.tsv",
                [dict(zip(abfields,["c1","1","12","+","same_symbol","ACC2","99","100"]))],abfields)
            write_table(p/"abricate_vfdb.tsv",[],abfields)
            cds=[dict(local_gene_id="CDS001",local_protein_id="CDS001",contig="c1",start=1,end=12,strand="+")]
            cfg={"string":{"schema":None},"databases":{"abricate_amr":"ncbi","abricate_virulence":"vfdb"}}
            normalize("0001",p,cds,cfg)
            self.assertEqual(len(read_table(p/"gene_calls.tsv")),1)
            self.assertEqual(len(read_table(p/"gene_evidence.tsv")),2)
            self.assertEqual(read_table(p/"gene_calls.tsv")[0]["canonical_gene_id"],"ncbi:ACC1")
            self.assertEqual(len(read_table(p/"call_conflicts.tsv")),1)

    def test_graph_vocab_train_only_and_missing_rows(self):
        from gene_string.string_graph import build_graph
        from gene_string.common import read_table
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            out=Path(d)
            a,b=out/"train_calls",out/"test_calls"
            a.mkdir();b.mkdir()
            fields=["canonical_gene_id","local_protein_id","call_type","status","category","isolate_id"]
            write_table(a/"gene_calls.tsv",[dict(zip(fields,["g_train","p1","gene","detected_integrity_unverified","AMR","001"]))],fields)
            write_table(b/"gene_calls.tsv",[dict(zip(fields,["g_test_only","p2","gene","detected_integrity_unverified","AMR","002"]))],fields)
            save_json(out/"split.json",{"assignments":{"001":"train","002":"test","003":"validation"}})
            write_table(out/"isolate_order.tsv",[{"isolate_id":i} for i in ["001","002","003"]],["isolate_id"])
            write_table(out/"protein_string_mapping.tsv",[],["isolate_id","local_protein_id","string_id","status"])
            link=out/"links.txt";link.write_text("protein1 protein2 combined_score\n")
            cfg={"protocol":"transductive","string":{"schema":None,"network":"functional"},
                 "thresholds":{"string_score":700}}
            mapping_manifest(out,cfg,[a,b],link)
            with patch("gene_string.string_graph.validate_string",return_value=({"links":link},set())), patch(
                    "gene_string.string_graph.successful_folders",return_value={"001":a,"002":b}):
                qc=build_graph(cfg,out)
            nodes=read_table(out/"nodes.tsv")
            self.assertEqual([r["canonical_gene_id"] for r in nodes],["g_train"])
            presence=read_table(out/"gene_presence.tsv")
            self.assertEqual(presence[0]["g_train"],"1")
            self.assertEqual(presence[1]["g_train"],"0")
            self.assertEqual(presence[2]["g_train"],"NA")
            self.assertEqual(qc["isolated_nodes"],1)

    def test_duplicate_string_edges_max_score_and_no_self(self):
        from gene_string.string_graph import build_graph
        from gene_string.common import read_table
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            out=Path(d);a=out/"calls";a.mkdir()
            fields=["canonical_gene_id","local_protein_id","call_type","status","category","isolate_id"]
            write_table(a/"gene_calls.tsv",[dict(zip(fields,[g,p,"gene","detected_integrity_unverified","AMR","001"]))
                        for g,p in [("g1","p1"),("g2","p2")]],fields)
            save_json(out/"split.json",{"assignments":{"001":"train"}})
            write_table(out/"isolate_order.tsv",[{"isolate_id":"001"}],["isolate_id"])
            mf=["isolate_id","local_protein_id","string_id","status"]
            write_table(out/"protein_string_mapping.tsv",[dict(zip(mf,["001",p,t,"clear"]))
                        for p,t in [("p1","s1"),("p2","s2")]],mf)
            link=out/"links.txt"
            link.write_text("protein1 protein2 combined_score\ns1 s2 700\ns2 s1 900\ns1 s1 1000\n")
            cfg={"protocol":"transductive","string":{"schema":None,"network":"functional"},
                 "thresholds":{"string_score":700}}
            mapping_manifest(out,cfg,[a],link)
            with patch("gene_string.string_graph.validate_string",return_value=({"links":link},{"s1","s2"})), patch(
                    "gene_string.string_graph.successful_folders",return_value={"001":a}):
                qc=build_graph(cfg,out)
            edges=read_table(out/"edges.tsv")
            self.assertEqual(len(edges),1)
            self.assertEqual(edges[0]["combined_score"],"900")
            self.assertEqual(float(edges[0]["weight"]),.9)
            self.assertEqual(qc["connected_components"],1)

    def test_raw_mic_unicode_and_whitespace_preserved(self):
        raw="  \u226432  "
        parsed=parse_mic(raw)
        self.assertEqual(parsed["raw_mic"],raw)
        self.assertEqual(parsed["operator"],"<=")
        self.assertEqual(parsed["log2_bound"],5)

    def test_upstream_tampering_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            path=Path(d)/"calls.tsv"
            path.write_text("original")
            hashes={str(path):digest(path)}
            verify_checksums(hashes,"fixture")
            path.write_text("tampered")
            with self.assertRaisesRegex(Blocked,"checksum mismatch"):
                verify_checksums(hashes,"fixture")

    def test_family_retains_ambiguous_paralog_and_excludes_edges(self):
        from gene_string.string_graph import build_graph
        from gene_string.common import read_table
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            out=Path(d);a=out/"calls";a.mkdir()
            fields=["canonical_gene_id","local_protein_id","call_type","status","category","isolate_id"]
            calls=[dict(zip(fields,[g,p,"gene","detected_integrity_unverified","AMR","001"]))
                   for g,p in [("g1","p1"),("g1","p2"),("g2","p3")]]
            write_table(a/"gene_calls.tsv",calls,fields)
            save_json(out/"split.json",{"assignments":{"001":"train"}})
            write_table(out/"isolate_order.tsv",[{"isolate_id":"001"}],["isolate_id"])
            mf=["isolate_id","local_protein_id","string_id","status"]
            write_table(out/"protein_string_mapping.tsv",[dict(zip(mf,["001",p,t,status])) for p,t,status in
                [("p1","s1","clear"),("p2","s1","ambiguous"),("p2","s2","ambiguous"),("p3","s3","clear")]],mf)
            link=out/"links.txt";link.write_text("protein1 protein2 combined_score\ns1 s3 900\n")
            cfg={"protocol":"transductive","string":{"schema":None,"network":"functional"},"thresholds":{"string_score":700}}
            mapping_manifest(out,cfg,[a],link)
            with patch("gene_string.string_graph.validate_string",return_value=({"links":link},{"s1","s2","s3"})), patch(
                    "gene_string.string_graph.successful_folders",return_value={"001":a}):
                qc=build_graph(cfg,out)
                self.assertEqual(qc["edges"],0)
                self.assertEqual(read_table(out/"nodes.tsv")[0]["mapping_status"],"ambiguous")
                # A stale mapping cannot be used after raw gene calls change.
                with (a/"gene_calls.tsv").open("a") as stream:
                    stream.write("tampered\n")
                with self.assertRaisesRegex(Blocked,"checksum mismatch"):
                    build_graph(cfg,out)

    def test_fusion_joins_both_embeddings_by_the_same_isolate_indices(self):
        from gene_string.models import CombinedModel
        class GenomicFixture(torch.nn.Module):
            output_dim=2
            def forward(self,x,*edges):
                return x
        gene=SharedGeneGNN(3,torch.empty(2,0,dtype=torch.long),torch.empty(0),hidden=8,dropout=0)
        model=CombinedModel("C",1,gene=gene,genomic=GenomicFixture(),hidden=8,dropout=0)
        model.head=torch.nn.Identity()
        x=torch.tensor([[1.,2.],[3.,4.],[5.,6.]],requires_grad=True)
        presence=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        indices=torch.tensor([2,0])
        joined=model(indices,presence,x,[])
        self.assertTrue(torch.allclose(joined[:,:2],x[indices]))
        self.assertTrue(torch.allclose(joined[:,2:],gene(presence[indices,:,None]),atol=1e-6))
        joined.sum().backward()
        self.assertTrue(torch.equal(x.grad[1],torch.zeros(2)))
        self.assertIsNotNone(gene.identity.grad)

    def test_successful_annotation_checksums_rechecked_before_mapping(self):
        from gene_string.annotation import successful_folders
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            out=Path(d);cache=out/"isolate";attempt=cache/"attempt-1";attempt.mkdir(parents=True)
            call=attempt/"gene_calls.tsv";call.write_text("header\n")
            save_json(cache/"complete.json",dict(attempt=str(attempt),input_sha256="source_hash",
                outputs={"gene_calls.tsv":digest(call)}))
            save_json(out/"source_manifest.json",{"001":{"sha256":"source_hash"}})
            write_table(out/"processing_status.tsv",[{"isolate_id":"001","status":"success","folder":str(attempt)}],
                ["isolate_id","status","folder"])
            self.assertEqual(successful_folders(out),{"001":attempt})
            call.write_text("changed\n")
            with self.assertRaisesRegex(Blocked,"checksum mismatch"):
                successful_folders(out)

if __name__=="__main__":
    unittest.main()
