from __future__ import division, print_function

import logging
import os

import numpy as np
from traits.trait_type import TraitType

from nipype import BaseInterface

from bct import *


from ..due import due, BibTeX
from ..citations import NEWMAN2002, FOSTER2010, HAGMANN2008, COLIZZA2006, OPSAHL2008, HEUVEL2011

from ..additional_functions import matrix_check

from ..base import NipyBaseInterface
from ...base import (
    TraitedSpec,
    traits,
    Tuple,
    File,
    OutputMultiPath,
    BaseInterfaceInputSpec,
    isdefined,
)


@due.dcite(BibTeX(NEWMAN2002), description="Unweighted assortativity coefficient")
@due.dcite(BibTeX(FOSTER2010), description="Unweighted assortativity coefficient")
@due.dcite(BibTeX(NEWMAN2002), description="Unweighted assortativity coefficient")
@due.dcite(BibTeX(FOSTER2010), description="Unweighted assortativity coefficient")
class AssortativityInputSpec(BaseInterfaceInputSpec):
    np_mat_file = File(
        exists=True,
        mandatory=True,
    )

    flag = traits.Int()

    algo_type = traits.Enum("weighted", "binary")


class AssortativityOutputSpec(TraitedSpec):
    assortativity_coefficient = traits.Float()

class Assortativity(BaseInterface):
    input_spec = AssortativityInputSpec
    output_spec = AssortativityOutputSpec

    def _run_interface(self, runtime):
        np_mat_file = self.inputs.np_mat_file
        flag = self.inputs.flag
        algo_type = self.inputs.algo_type
        np_mat = np.load(np_mat_file)

        miss = matrix_check(np_mat, square_check=True, symmetry_check=False, binary_check = False, dimension=2)
        if miss:
            raise ValueError("matrix is not of equal size for assortativity algorithm")


        if flag == 0:
            logging.warning("Assortativity: Flag is 0, assuming it is correct")
            if matrix_check(np_mat, square_check=False, symmetry_check=True, binary_check = False):
                raise ValueError('Assortativity (binary-undirected): input matrix must be undirected')
            if algo_type == 'weighted':
                assortativity_coefficient = assortativity_wei(np_mat, flag)
            else:
                assortativity_coefficient = assortativity_bin(np_mat, flag)
        elif flag in [1,2,3,4]:
            if algo_type == 'weighted':
                assortativity_coefficient = assortativity_wei(np_mat_file, flag)
            else:
                assortativity_coefficient = assortativity_bin(np_mat_file, flag)
        else:
            raise ValueError("Assortativity: unknown flag")

        self.assortativity_coefficient = assortativity_coefficient

        return runtime

    def _list_outputs(self):
        outputs = self.output_spec().get()
        outputs['assortativity_coefficient'] = self.assortativity_coefficient
        return outputs


class CorePeripheryInputSpec(BaseInterfaceInputSpec):
    np_mat_file = File(
        exists=True,
        mandatory=True,
    )

    gamma = traits.Float(1.0)
    C0 = File(
        exists=True,
        mandatory=True,
    )
    seed = traits.Int(0)

class CorePeripheryOutputSpec(TraitedSpec):
    core = File(
        exists=True,
    )
    q = traits.Float()

class CorePeriphery(BaseInterface):
    input_spec = CorePeripheryInputSpec
    output_spec = CorePeripheryOutputSpec

    def _run_interface(self, runtime):
        np_mat_file = self.inputs.np_mat_file
        gamma = self.inputs.gamma
        C0 = self.inputs.C0
        seed = self.inputs.seed

        if seed == 0:
            logging.warning("CorePeriphery: Seed is 0, assuming no seed was given")

        np_mat = np.load(np_mat_file)
        C0 = np.load(C0)

        C, q = core_periphery_dir(np_mat, gamma, seed, C0)

        np.save(os.path.abspath("core"), C)

        self.q = q
        return runtime

    def _list_outputs(self):
        outputs = self.output_spec().get()
        outputs["core"] = os.path.abspath("core")
        outputs['q'] = self.q
        return outputs


@due.dcite(BibTeX(HAGMANN2008), description="Unweighted directed k-core")
@due.dcite(BibTeX(HAGMANN2008), description="Unweighted undirected k-core")
class KCoreInputSpec(BaseInterfaceInputSpec):
    np_mat_file = File(
        exists=True,
        mandatory=True)
    k_level = traits.Int()
    peel = traits.Bool()
    algo_type = traits.Enum("binary-undirected", "binary-directed")

class KCoreOutputSpec(TraitType):
    kcore_file = File(
        exists=True,
        mandatory=True)
    kcore_size = traits.Int()
    peelorder = File()
    peellevel = File()

class KCore(BaseInterface):
    input_spec = KCoreInputSpec
    output_spec = KCoreOutputSpec

    def _run_interface(self, runtime):
        np_mat_file = self.inputs.np_mat_file
        k_level = self.inputs.k_level
        peel = self.inputs.peel
        algo_type = self.inputs.algo_type

        np_mat = np.load(np_mat_file)

        match algo_type:
            case "binary-undirected":
                miss = matrix_check(mat = np_mat, square_check = True, symmetry_check = True, binary_check=True, dimension = 2)
                if miss:
                    raise ValueError(f"Matrix shows {miss} for bu kcore algorithm")
                else:
                    CIJ, kn, peelorder, peellevel = kcore_bu(np_mat, k = k_level, peel = peel)
            case "binary-directed":
                miss = matrix_check(mat = np_mat, square_check = True, symmetry_check = False, binary_check=True, dimension = 2)
                if miss:
                    raise ValueError(f"Matrix shows {miss} for bd kcore algorithm")
                else:
                    CIJ, kn, peelorder, peellevel = kcore_bd(np_mat, k=k_level, peel=peel)

        np.save(os.path.abspath("CIJ"), CIJ)
        self.kn = kn
        np.save(os.path.abspath("peelorder"), peelorder)
        np.save(os.path.abspath("peellevel"), peellevel)

        return runtime

    def _list_outputs(self):
        outputs = self.output_spec().get()
        outputs['kcore_file'] = os.path.abspath("CIJ")
        outputs['kcore_size'] = self.kn
        outputs['peelorder'] = os.path.abspath("peelorder")
        outputs['peellevel'] = os.path.abspath("peellevel")
        return outputs



class LocalAssortativityInputSpec(BaseInterfaceInputSpec):
    np_mat_file = File(
        exists=True,
        mandatory=True
    )

class LocalAssortativityOutputSpec(TraitType):
    local_assortativity_pos = File()
    local_assortativity_neg = File()

class LocalAssortativity(BaseInterface):
    input_spec = LocalAssortativityInputSpec
    output_spec = LocalAssortativityOutputSpec

    def _run_interface(self, runtime):
        np_mat_file = self.inputs.np_mat_file
        np_mat = np.load(np_mat_file)
        miss = matrix_check(np_mat, square_check = True, symmetry_check = True, binary_check = False, dimension = 2)
        if miss:
            raise ValueError(f"Matrix shows {miss}. Required for wu local assortativity algorithm")
        else:
            loc_assort_pos, loc_assort_neg = local_assortativity_wu_sign(np_mat)
            np.save(os.path.abspath("loc_assort_pos"), loc_assort_pos)
            np.save(os.path.abspath("loc_assort_neg"), loc_assort_neg)

        return runtime

    def _list_outputs(self):
        outputs = self.output_spec().get()
        outputs['local_assortativity_pos'] = os.path.abspath("loc_assort_pos")
        outputs['local_assortativity_neg'] = os.path.abspath("loc_assort_neg")
        return outputs



@due.dcite(BibTeX(COLIZZA2006), description="Rich club; binary, directed")
@due.dcite(BibTeX(OPSAHL2008), description="Rich club; binary, directed")
@due.dcite(BibTeX(HEUVEL2011), description="Rich club; binary, directed")
@due.dcite(BibTeX(COLIZZA2006), description="Rich club; binary, undirected")
@due.dcite(BibTeX(OPSAHL2008), description="Rich club; binary, undirected")
@due.dcite(BibTeX(HEUVEL2011), description="Rich club; binary, undirected")
@due.dcite(BibTeX(COLIZZA2006), description="Rich club; weighted, directed")
@due.dcite(BibTeX(OPSAHL2008), description="Rich club; weighted, directed")
@due.dcite(BibTeX(HEUVEL2011), description="Rich club; weighted, directed")
@due.dcite(BibTeX(COLIZZA2006), description="Rich club; weighted, undirected")
@due.dcite(BibTeX(OPSAHL2008), description="Rich club; weighted, undirected")
@due.dcite(BibTeX(HEUVEL2011), description="Rich club; weighted, undirected")

class RichClubInputSpec(BaseInterfaceInputSpec):
    cij_mat_file = File(
        exists=True,
        mandatory=True
    )
    k_level = traits.Int()
    algorithm_type = traits.Enum(
        "binary-directed",
        "binary-undirected",
        "weighted-undirected",
        "weighted-directed"
    )

class RichClubOutputSpec(TraitType):
    rich_club_coef = File()
    nodes_above_k = traits.Int()
    edges_above_k = traits.Float()


class RichClub(BaseInterface):
    input_spec = RichClubInputSpec
    output_spec = RichClubOutputSpec

    def _run_interface(self, runtime):
        cij_mat_file = self.inputs.cij_mat_file
        cij_mat = np.load(cij_mat_file)
        k_level = self.inputs.k_level
        algorithm_type = self.inputs.algorithm_type

        match algorithm_type:
            case "binary-directed":
                miss = matrix_check(cij_mat, square_check = True, symmetry_check = False, binary_check = True, dimension = 2)
                if miss:
                    raise ValueError(f"matrix shows {miss} for binary directed rich club algorithm")
                R, Nk, Ek = rich_club_bd(cij_mat, k_level)

                self.nodes_above_k = Nk
                self.edges_above_k = Ek

            case "binary-undirected":
                miss = matrix_check(cij_mat, square_check = True, symmetry_check = True, binary_check = True, dimension = 2)
                if miss:
                    raise ValueError(f"matrix shows {miss} for binary undirected rich club algorithm")
                R, Nk, Ek = rich_club_bd(cij_mat, k_level)

                self.nodes_above_k = Nk
                self.edges_above_k = Ek

            case "weighted-undirected":
                miss = matrix_check(cij_mat, square_check = True, symmetry_check = True, binary_check = False, dimension = 2)
                if miss:
                    raise ValueError(f"matrix shows {miss} for weighted undirected rich club algorithm")
                R = rich_club_wu(cij_mat, k_level)

            case "weighted-directed":
                miss = matrix_check(cij_mat, square_check = True, symmetry_check = False, binary_check = False, dimension = 2)
                if miss:
                    raise ValueError(f"matrix shows {miss} for weighted directed rich club algorithm")
                R = rich_club_wd(cij_mat, k_level)

        np.save(os.path.abspath("rich_club_coef"), R)

        return runtime

    def _list_outputs(self):
        outputs = self._outputs().get()
        outputs["rich_club_coef"] = os.path.abspath("rich_club_coef")
        outputs["nodes_above_k"] = self.nodes_above_k
        outputs["edges_above_k"] = self.edges_above_k

        return outputs


class ScoreInputSpec(BaseInterfaceInputSpec):
    cij_mat_file = File(
        exists=True,
    )
    s_core = traits.Int()

class ScoreOutputSpec(TraitType):
    cij_score = File()
    s_core_size = traits.Int()

class Score(BaseInterface):
    input_spec = ScoreInputSpec
    output_spec = ScoreOutputSpec
    def _run_interface(self, runtime):
        cij_mat_file = self.inputs.cij_mat_file
        s_core = self.inputs.s_core
        cij_mat = np.load(cij_mat_file)

        miss = matrix_check(cij_mat, square_check = True, symmetry_check = False, binary_check = False, dimension = 2)
        if miss:
            raise ValueError(f"matrix shows {miss} for s-core computation")

        cij_score, sn = score_wu(cij_mat, s_core)

        np.save(os.path.abspath("cij_score"), cij_score)
        self.s_core_size = sn
        return runtime

    def _list_outputs(self):
        outputs = self._outputs().get()
        outputs["cij_score"] = os.path.abspath("cij_score")
        outputs["s_core_size"] = self.s_core_size
        return outputs

class CliqueCommunityInputSpec(BaseInterfaceInputSpec):
    np_mat_file = File(
        exists=True,
        mandatory=True,
    )
    clique_threshold = traits.Float()

class CliqueCommunityOutputSpec(TraitType):
    clique_community = File()

class CliqueCommunity(BaseInterface):
    input_spec = CliqueCommunityInputSpec
    output_spec = CliqueCommunityOutputSpec
    def _run_interface(self, runtime):
        np_mat_file = self.inputs.np_mat_file
        clique_threshold = self.inputs.clique_threshold
        np_mat = np.load(np_mat_file)
        miss = matrix_check(np_mat, square_check = True, symmetry_check = True, binary_check = True, dimension = 2)
        if miss:
            raise ValueError(f"matrix shows {miss} for clique community computation")
        clique_community = clique_communities(np_mat, clique_threshold)
        np.save(os.path.abspath("clique_community"), clique_community)
        return runtime

    def _list_outputs(self):
        outputs = self._outputs().get()
        outputs["clique_community"] = os.path.abspath("clique_community")
        return outputs