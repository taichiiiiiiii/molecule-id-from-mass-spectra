"""Issue #369: 脂肪族の鎖への CH2 の挿入・削除（1 段）。事前登録 issuecomment-7358742940 の編集の一覧そのもの。

(i) 挿入: 環に入っていない単結合で、両端がともに sp3 の炭素、両端の重原子の次数がともに 2 以上 → 間に CH2 を 1 つ入れる
(ii) 削除: 環に入っていない sp3 の炭素で H がちょうど 2・重原子の次数がちょうど 2・両隣がともに炭素 → 除いて両隣を単結合でつなぐ
          （両隣が元から結合している／つないだ結合が環に入るときは除く）
順: 挿入（結合の番号の昇順）→ 削除（原子の番号の昇順）。同じ親の中の重複は生成物の canonical SMILES で除く。
RDKit だけを使う（V66AG のコードは写していない）。
"""
from typing import List, Tuple

from rdkit import Chem

CH2_MASS = 14.015650064  # C + 2H (monoisotopic)


def _sp3_carbon(a) -> bool:
    return a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3


def insertion_sites(mol) -> List[int]:
    out = []
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if not (_sp3_carbon(a1) and _sp3_carbon(a2)):
            continue
        if a1.GetDegree() < 2 or a2.GetDegree() < 2:   # heavy-atom degree (H implicit)
            continue
        out.append(b.GetIdx())
    return out


def deletion_sites(mol) -> List[int]:
    out = []
    for a in mol.GetAtoms():
        if not _sp3_carbon(a) or a.IsInRing():
            continue
        if a.GetTotalNumHs() != 2 or a.GetDegree() != 2 or a.GetFormalCharge() != 0:
            continue
        nb = a.GetNeighbors()
        if not all(n.GetAtomicNum() == 6 for n in nb):
            continue
        if mol.GetBondBetweenAtoms(nb[0].GetIdx(), nb[1].GetIdx()) is not None:
            continue
        out.append(a.GetIdx())
    return out


def _finish(rw) -> str:
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return Chem.MolToSmiles(m)


def insert_ch2(mol, bond_idx: int):
    b = mol.GetBondWithIdx(bond_idx)
    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    rw = Chem.RWMol(mol)
    rw.RemoveBond(i, j)
    k = rw.AddAtom(Chem.Atom(6))
    rw.AddBond(i, k, Chem.BondType.SINGLE)
    rw.AddBond(k, j, Chem.BondType.SINGLE)
    # i, j keep their heavy-atom degree (lose each other, gain k), so their H counts stay valid; k gets 2 implicit H
    return _finish(rw)


def delete_ch2(mol, atom_idx: int):
    a = mol.GetAtomWithIdx(atom_idx)
    n1, n2 = [n.GetIdx() for n in a.GetNeighbors()]
    rw = Chem.RWMol(mol)
    rw.AddBond(n1, n2, Chem.BondType.SINGLE)
    rw.RemoveAtom(atom_idx)            # indices above atom_idx shift down by one
    m = rw.GetMol()
    a1 = n1 - (1 if n1 > atom_idx else 0); a2 = n2 - (1 if n2 > atom_idx else 0)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    nb = m.GetBondBetweenAtoms(a1, a2)
    if nb is None or nb.IsInRing():
        return None
    return Chem.MolToSmiles(m)


def ch2_edits(smiles: str) -> List[Tuple[str, str]]:
    """All one-step products [(kind, smiles)] in the registered order, de-duplicated by canonical SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    out, seen = [], set()
    for bi in insertion_sites(mol):
        s = insert_ch2(mol, bi)
        if s and s not in seen:
            seen.add(s); out.append(('ins', s))
    for ai in deletion_sites(mol):
        s = delete_ch2(mol, ai)
        if s and s not in seen:
            seen.add(s); out.append(('del', s))
    return out
