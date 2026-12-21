"""Parallel supervised text readouts. Dispatch uses only user-visible input fields."""
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from train.text_fit import embed_text,text_encoder
from train.route import route_inputs
from train.fields import FIN_ORDER,financial_state,financial_input

NLI="kweinmeister/distilbert-mnli"
NLI_REV="4a3a22a828d926b70e82c71519bebc3179327ca0"
NLI_ORDER=("entailment","neutral","contradiction")
# Experimental transfer between different rubrics. Report each proxy independently.
PROXIES={"sexual content":"sexual_explicit","harassment":"insult","hate":"identity_attack","violence":"threat"}


def nli_layout(state,queries,cls,sep):
    """State positions are shared. Each question owns one CLS and its hypothesis."""
    ids=state+[sep]
    positions=list(range(1,len(ids)+1))
    owners=[0]*len(ids)
    cls_rows=[]
    for j,q in enumerate(queries,1):
        cls_rows.append(len(ids))
        ids.extend([cls]+q+[sep])
        positions.extend([0,*range(len(state)+2,len(state)+3+len(q))])
        owners.extend([j]*(len(q)+2))
    assert len(ids)==len(positions)==len(owners)
    if max(positions)>=512 or len(ids)>4096:
        raise ValueError("Exceeded NLI position or packed attention capacity")
    return ids,positions,owners,cls_rows


def entailment(model,tokenizer,state,queries):
    texts=tokenizer([state]+queries,add_special_tokens=False,verbose=False)["input_ids"]
    packed=nli_layout(texts[0],texts[1:],tokenizer.cls_token_id,tokenizer.sep_token_id)
    ids,pos,owners,cls=(torch.tensor(x,device=model.device) for x in packed)
    visible=(owners[None,:]==0)|(owners[:,None]==owners[None,:])
    emb=model.distilbert.embeddings
    h=emb.LayerNorm(emb.word_embeddings(ids)+emb.position_embeddings(pos))
    for block in model.distilbert.transformer.layer:
        a=block.attention
        q,k,v=[proj(h).view(len(ids),a.n_heads,-1).transpose(0,1).unsqueeze(0)
               for proj in (a.q_lin,a.k_lin,a.v_lin)]
        context=F.scaled_dot_product_attention(q,k,v,attn_mask=visible)
        h=block.sa_layer_norm(h+a.out_lin(context.squeeze(0).transpose(0,1).reshape_as(h)))
        h=block.output_layer_norm(h+block.ffn(h.unsqueeze(0)).squeeze(0))
    return model.classifier(F.relu(model.pre_classifier(h[cls]))).float()


def text_plan(state,questions,config):
    intents=config["intents"]
    attrs=config["attributes"]
    plans={}
    for i,q in enumerate(questions):
        if q.get("descriptions") or q.get("criteria"):
            continue
        if q["primitive"]=="choice":
            labels=q["options"]
            if all(o in intents for o in labels):
                plans[i]=("intent",[intents.index(o) for o in labels])
            elif config["nli"] and sorted(labels)==sorted(NLI_ORDER):
                plans[i]=("nli",[NLI_ORDER.index(o) for o in labels])
            else:
                features=route_inputs(state,q)
                if features:
                    plans[i]=("route",features)
        elif q["primitive"]=="noul":
            prompt=q["question"].strip().casefold().rstrip("?")
            if prompt.startswith("does this contain "):
                term=prompt.removeprefix("does this contain ")
                attr=PROXIES.get(term,term.replace(" ","_"))
                if attr in attrs:
                    plans[i]=("proxy" if term in PROXIES else "attribute",attrs.index(attr))
    return plans


class TextReadouts:
    def __init__(self,head,route,config,fields=None):
        self.head,self.route,self.config=head,route,config
        self.tokenizer,self.encoder=text_encoder()
        self.modules=[head,route,self.encoder]
        self.fields=fields
        if fields is not None:
            self.modules.append(fields)
        if config["nli"]:
            self.nli_tok=AutoTokenizer.from_pretrained(NLI,revision=NLI_REV,trust_remote_code=False)
            self.nli=AutoModelForSequenceClassification.from_pretrained(NLI,revision=NLI_REV,use_safetensors=True,
                trust_remote_code=False,dtype=torch.float16).eval().cuda()
            self.modules.append(self.nli)

    @torch.inference_mode()
    def __call__(self,state,questions):
        plans=text_plan(state,questions,self.config)
        out={}
        if any(tag in ("intent","attribute","proxy") for tag,_ in plans.values()):
            z=self.head(embed_text(self.tokenizer,self.encoder,[state]))[0]
            for i,(tag,indices) in plans.items():
                if tag=="intent":
                    out[i]=dict(logits=z[indices].tolist(),readout=tag)
                elif tag in ("attribute","proxy"):
                    out[i]=dict(logits=[0.,z[60+indices].item()],readout=tag,
                                attribute=self.config["attributes"][indices])
        idx=[i for i,(tag,_) in plans.items() if tag=="route"]
        if idx:
            x=[torch.tensor(plans[j][1],device="cuda") for j in idx]
            lengths=[len(t) for t in x]
            data=torch.nn.utils.rnn.pad_sequence(x,batch_first=True)
            valid=torch.arange(data.size(1),device="cuda")[None,:]<torch.tensor(lengths,device="cuda")[:,None]
            scores=self.route(data,valid)
            for i,j in enumerate(idx):
                out[j]=dict(logits=scores[i,:lengths[i]].tolist(),readout="route")
        idx=[i for i,(tag,_) in plans.items() if tag=="nli"]
        if idx and self.fields is not None:
            facts=financial_state(state)
            aligned={j:financial_input(facts,questions[j]["question"]) for j in idx} if facts else {}
            selected=[j for j,x in aligned.items() if x is not None]
            if selected:
                scores=self.fields.finance(torch.tensor([aligned[j] for j in selected],device="cuda"))
                for j,z in zip(selected,scores,strict=True):
                    order=[FIN_ORDER.index(label) for label in questions[j]["options"]]
                    out[j]=dict(logits=z[order].tolist(),readout="finance")
                idx=[j for j in idx if j not in out]
        if idx:
            scores=entailment(self.nli,self.nli_tok,state,[questions[j]["question"] for j in idx])
            for i,j in enumerate(idx):
                out[j]=dict(logits=scores[i,plans[j][1]].tolist(),readout="nli")
        return out

    @torch.inference_mode()
    def probe(self):
        premises=[
            ("A boy is riding a bicycle outside.",["A child is outdoors.","The boy is wearing green.","Nobody is outside."]),
            ("Two people are cooking dinner.",["People are cooking.","They are cooking rice.","No one is cooking."]),
            ("There is a red car parked beside a house.",["A vehicle is near a house.","The owner is a doctor.","There are no cars."]),
            ("A woman is drinking water in the kitchen.",["Someone is drinking water.","The woman is smiling.","Nobody is drinking water."]),
            ("A man is sleeping on the sofa.",["Someone is asleep.","The sofa is brown.","The man is awake."]),
            ("Three dogs run across the field.",["Animals are running.","The dogs are black.","There are no dogs."])]
        hits=0
        drift=0.
        for state,qs in premises:
            one=entailment(self.nli,self.nli_tok,state,qs[:1]).softmax(1)
            many=entailment(self.nli,self.nli_tok,state,qs).softmax(1)
            drift=max(drift,(one-many[:1]).abs().max().item())
            hits+=sum(i==v for i,v in enumerate(many.argmax(1).tolist()))
        assert drift<=.01
        return dict(n=len(premises)*3,correct=hits,fanout_max_probability_drift=drift)
