"""Move the exposed, scored cohort into a new fitting archive."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from prepare_five_diversity import add, data, dev_fingerprint, digest, identities

PRIOR = "4fd74a7eadd0824cf4a3da17ae161ad3b825d5ed31d6e7374af3916823a45478"
EXPOSED = "54b511db8c89fc278c12e2de7b255f29057e28a6ad47060b842e246f2a3c7cae"


def prepare(prior, exposed, output, receipt):
    if (digest(prior.read_bytes()),digest(exposed.read_bytes()))!=(PRIOR,EXPOSED):
        raise ValueError("Unexpected fitting or explicitly retired test archive.")
    with ZipFile(prior) as old, ZipFile(exposed) as new, ZipFile(output,"w") as final:
        rows=json.loads(old.read("rows.json"))
        prep=json.loads(old.read("preparation.json"))
        additions=json.loads(new.read("rows.json"))
        people=json.loads(new.read("manifest.json"))["people"]
        if len(additions)!=195 or len(people)!=3:
            raise ValueError("The retired cohort must supply 195 registered frames from three players.")
        a,b=identities(rows),identities(additions)
        if any(a[k]&b[k] for k in a):
            raise ValueError("Prior fitting or development overlaps the retired cohort.")
        for name in old.namelist():
            if name not in ("rows.json","preparation.json"):
                add(final,name,old.read(name))
        for r in additions:
            if r["split"]!="test" or not r["paired"]:
                raise ValueError("Unexpected retired row.")
            for path,checksum in (("file","sha256"),("fretboard_file","fretboard_sha256")):
                pixels=new.read(r[path])
                if digest(pixels)!=r[checksum]:
                    raise ValueError("Changed registered test crop.")
                r[path]="retired-next/"+r[path]
                add(final,r[path],pixels)
            r.update(split="train",pool="retired_next_fit")
        train=[r for r in rows if r["split"]=="train"]+additions
        dev=[r for r in rows if r["split"]=="validation"]
        if len(train)!=2304 or len(dev)!=171 or dev_fingerprint(dev)!=prep["development_membership_sha256"]:
            raise ValueError("Development membership or fitting count changed.")
        prep.update(fitting_rows=len(train),added_rows=195,retired_test_sha256=EXPOSED,previous_archive_sha256=PRIOR,
                    training_players=sorted({r["player"] for r in train}),training_sources=sorted({r["source"] for r in train}),
                    player_aliases=sorted(set(prep["player_aliases"])|set(people)|set(people.values())))
        add(final,"rows.json",data(train+dev))
        add(final,"preparation.json",data(prep))
    receipt.write_bytes(data(dict(**prep,archive_sha256=digest(output.read_bytes()))))
    print(receipt, digest(output.read_bytes()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("prior","exposed","output","receipt"):
        cli.add_argument("--"+arg,required=True,type=Path)
    opt=cli.parse_args()
    prepare(opt.prior,opt.exposed,opt.output,opt.receipt)
