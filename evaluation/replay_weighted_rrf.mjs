// Exploratory weighted RRF replay; no third-party dependencies.
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
function replay(report, grid, sourceBlob) {
  const ids=report.question_ids;
  if(!report.complete||ids.length!==64||new Set(ids).size!==64||report.config.candidate_depth!==60||report.config.final_depth!==20) throw Error("Unexpected source report");
  const k=report.config.rrf_k, depth=20;
  const cmp=(a,b)=>a<b?-1:a>b?1:0;
  const fuse=(b,d,wb,wd)=>{
    const scores=new Map();
    for(const [rows,w] of [[b,wb],[d,wd]]) {
      if(w===0)continue;
      rows.forEach((id,i)=>scores.set(id,(scores.get(id)||0)+w/(k+i+1)));
    }
    return [...scores].sort((a,b)=>b[1]-a[1]||cmp(a[0],b[0])).slice(0,depth).map(x=>x[0]);
  };
  const metric=(ranking,gold)=>{
    const ranks=gold.map(id=>ranking.indexOf(id)+1).filter(r=>r>0);
    const first=ranks.length?Math.min(...ranks):null;
    return {recall_at_10:ranks.filter(r=>r<=10).length/gold.length,mrr_at_20:first?1/first:0,hit_at_10:first!==null&&first<=10,first_rank:first};
  };
  const avg=(rows)=>Object.fromEntries(["recall_at_10","mrr_at_20","hit_at_10"].map(key=>[key,rows.reduce((s,r)=>s+Number(r[key]),0)/rows.length]));
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  const check=(cond,msg)=>{if(!cond)throw Error(msg)};
  check(same(fuse(["a","b"],["b","a"],1,1),["a","b"]),"tie breaks by id");
  check(same(fuse(["a","b"],["b","a"],2,1),["a","b"]),"lexical weighting");
  check(same(fuse(["a","b"],["b","a"],1,2),["b","a"]),"dense weighting");
  check(same(fuse(["a"],["b"],1,0),["a"]),"zero arm must not contribute");
  check(metric(["a","b"],["b","c"]).recall_at_10===0.5&&metric(["a","b"],["b","c"]).mrr_at_20===0.5,"multi-gold recall and MRR");
  const fixtures=ids.map(id=>{
    const b=report.arms.bm25.per_query[id],d=report.arms.dense.per_query[id],h=report.arms.rrf.per_query[id];
    for(const a of [b,d,h])check(a.ranking.length===20&&new Set(a.ranking).size===20,"source ranking depth or duplicates "+id);
    const gold=Object.keys(b.gold_ranks).sort();
    check(gold.length>0&&same(gold,Object.keys(d.gold_ranks).sort())&&same(gold,Object.keys(h.gold_ranks).sort()),"qrels mismatch "+id);
    return {id,b:b.ranking,d:d.ranking,h:h.ranking,gold};
  });
  const historical=Object.fromEntries(["bm25","dense","rrf"].map((name,i)=>{
    const key=["b","d","h"][i];const metrics=avg(fixtures.map(f=>metric(f[key],f.gold)));
    for(const [m,v] of Object.entries(metrics))check(Math.abs(v-report.arms[name][m])<1e-12,"historical metric mismatch "+name+" "+m);
    return [name,metrics];
  }));
  const baseline=fixtures.map(f=>metric(fuse(f.b,f.d,1,1),f.gold));
  const results=grid.map(([wb,wd])=>{
    const per=fixtures.map((f,i)=>{
      const ranking=fuse(f.b,f.d,wb,wd),m=metric(ranking,f.gold),b=baseline[i],orig=metric(f.b,f.gold);
      return {id:f.id,...m,delta_recall:m.recall_at_10-b.recall_at_10,delta_mrr:m.mrr_at_20-b.mrr_at_20,baseline_hit:b.hit_at_10,bm25_hit:orig.hit_at_10};
    });
    const metrics=avg(per);
    return {weights:{bm25:wb,dense:wd},...metrics,delta_recall:metrics.recall_at_10-historical.rrf.recall_at_10,delta_vs_replay_recall:metrics.recall_at_10-avg(baseline).recall_at_10,delta_vs_replay_mrr:metrics.mrr_at_20-avg(baseline).mrr_at_20,miss_to_hit:per.filter(q=>!q.baseline_hit&&q.hit_at_10).map(q=>q.id),hit_to_miss:per.filter(q=>q.baseline_hit&&!q.hit_at_10).map(q=>q.id),bm25_hit_to_miss:per.filter(q=>q.bm25_hit&&!q.hit_at_10).map(q=>q.id),per_query:per};
  });
  const originalMatch=fixtures.filter(f=>same(fuse(f.b,f.d,1,1),f.h)).length;
  return {schema:"weighted-rrf-replay/v1",source_report_blob:sourceBlob,scope:"Exploratory retrospective top-20-per-retriever replay on all 64 previously inspected Confluence queries; not the original top-60 candidate benchmark or independent holdout.",candidate_depth:20,final_depth:20,k,grid,query_count:ids.length,verification:{fixture_checks:5,historical_metrics_recomputed:true,exact_unweighted_ranking_matches_original:originalMatch},historical,results,latency:"Not measured: archived rankings only; no online retrieval or model run.",verdict:"Exploratory only; no deployment or generalization claim."};
}
const grid = [[1,1],[2,1],[1,2],[3,1],[1,3],[4,1],[1,4]];
const [input = 'runs/enterprise-rag-qwen-core-v1/report.json', output] = process.argv.slice(2);
const raw = readFileSync(input);
const blob = createHash('sha1').update('blob '+raw.length+'\0').update(raw).digest('hex');
const result = replay(JSON.parse(raw.toString('utf8')), grid, blob);
const json = JSON.stringify(result,null,2)+'\n';
if(output) writeFileSync(output,json,{flag:'wx'}); else process.stdout.write(json);
