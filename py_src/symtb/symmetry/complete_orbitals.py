import numpy as np
import sys
import json
import copy
from pathlib import Path

from symtb.name_conventions import orbital_map

def build_orbital_vectors(parsed_config):
    """
    The orbital vector is a binary array where 1 indicates an active orbital
    and 0 indicates an inactive orbital. This represents which orbitals are
    included in the tight-binding basis for each atom.

    Example:
    If atom B has orbitals ['2pz', '2s'], the vector will have 1's at
    indices corresponding to 2s and 2pz, and 0's elsewhere.

    Args:
        parsed_config:  Dictionary containing atom types and their orbitals

    Returns: Dictionary mapping atom position names to their orbital vectors (78-dim binary arrays)

    """
    # Build vectors for each atom position
    atom_orbital_vectors = {}
    # Iterate over Wyckoff positions (formerly atom_positions)
    for atom in parsed_config['Wyckoff_positions']:
        # CHANGED: 'label' -> 'position_name'
        position_name = atom["position_name"]  # Wyckoff position identifier

        # Get orbitals for this Wyckoff position from configuration
        # Using Wyckoff_position_types instead of atom_types
        orbitals = atom['orbitals']
        # Create 78-dimensional binary orbital vector (all zeros initially)
        orbital_vector = np.zeros(78)
        # Set 1 for each active orbital
        for orbital in orbitals:
            if orbital in orbital_map:
                orbital_vector[orbital_map[orbital]] = 1
            else:
                print(f"Warning: Orbital '{orbital}' for atom '{position_name}' not recognized", file=sys.stderr)

        atom_orbital_vectors[position_name] = orbital_vector

    return atom_orbital_vectors



def run_complete_orbitals(combined_input):
    """
    Main entry point for completing orbitals based on symmetry constraints.
    Replaces the old stdin/stdout JSON script.

    Args:
        combined_input: Dictionary containing 'parsed_config' and 'space_group_representations'

    Returns:
        Dictionary containing updated orbital vectors, added orbitals, and representations
    """
    # Extract configuration and space group data
    parsed_config = combined_input["parsed_config"]
    space_group_representations = combined_input["space_group_representations"]

    repr_s, repr_p, repr_d, repr_f = space_group_representations["repr_s_p_d_f"]

    repr_s_np = np.array(repr_s)
    repr_p_np = np.array(repr_p)
    repr_d_np = np.array(repr_d)
    repr_f_np = np.array(repr_f)

    num_operations, _, _ = repr_s_np.shape

    # ==============================================================================
    # Build combined orbital representation matrix
    # ==============================================================================
    orbital_nums_spdf = np.array([
        1,           # 1s
        1, 3,        # 2s, 2p
        1, 3, 5,     # 3s, 3p, 3d
        1, 3, 5, 7,  # 4s, 4p, 4d, 4f
        1, 3, 5, 7,  # 5s, 5p, 5d, 5f
        1, 3, 5, 7,  # 6s, 6p, 6d, 6f
        1, 3, 5, 7,  # 7s, 7p, 7d, 7f
    ])

    orbital_max_dim = np.sum(orbital_nums_spdf)
    spdf_combined = np.zeros((num_operations, orbital_max_dim, orbital_max_dim))

    # Fill the diagonal blocks of spdf_combined
    for j in range(num_operations):
        current_idx = 0
        for block_size in orbital_nums_spdf:
            if block_size == 1:
                spdf_combined[j, current_idx:current_idx + 1, current_idx:current_idx + 1] = repr_s_np[j]
            elif block_size == 3:
                spdf_combined[j, current_idx:current_idx + 3, current_idx:current_idx + 3] = repr_p_np[j]
            elif block_size == 5:
                spdf_combined[j, current_idx:current_idx + 5, current_idx:current_idx + 5] = repr_d_np[j]
            elif block_size == 7:
                spdf_combined[j, current_idx:current_idx + 7, current_idx:current_idx + 7] = repr_f_np[j]
            current_idx += block_size

    # Find which orbitals are coupled by symmetry
    non_zero_spdf_combined = np.sum(np.abs(spdf_combined), axis=0) > 1e-6

    # Build initial orbital vectors from user input
    atom_orbital_vectors = build_orbital_vectors(parsed_config)

    # ==============================================================================
    # Complete orbital sets using symmetry coupling
    # ==============================================================================
    updated_atom_orbital_vectors = {}
    added_orbitals_dict = {}

    for atom_name, orbital_vector in atom_orbital_vectors.items():
        updated_vector = copy.deepcopy(orbital_vector)
        active_orbital_indices = np.where(orbital_vector == 1)[0]

        for orbital_idx in active_orbital_indices:
            coupled_orbital_indices = np.where(non_zero_spdf_combined[:, orbital_idx])[0]
            updated_vector[coupled_orbital_indices] = 1

        updated_atom_orbital_vectors[atom_name] = updated_vector

        # Report which orbitals were added
        added_indices = np.where((updated_vector == 1) & (orbital_vector == 0))[0]
        if len(added_indices) > 0:
            added_orbitals = [k for k, v in orbital_map.items() if v in added_indices]
            added_orbitals_dict[atom_name] = added_orbitals
        else:
            added_orbitals_dict[atom_name] = []

    atom_orbital_vectors = updated_atom_orbital_vectors

    # ==============================================================================
    # Extract symmetry representations for active orbitals only
    # ==============================================================================
    repr_on_active_orbitals = {}

    for atom_name, orbital_vector in atom_orbital_vectors.items():
        active_indices = np.where(orbital_vector == 1)[0]

        if len(active_indices) > 0:
            idx = np.ix_(active_indices, active_indices)
            repr_matrices_for_atom = []
            for sym_op in range(num_operations):
                submatrix = spdf_combined[sym_op][idx]
                repr_matrices_for_atom.append(submatrix)
            repr_on_active_orbitals[atom_name] = np.array(repr_matrices_for_atom)
        else:
            repr_on_active_orbitals[atom_name] = np.array([])

    # ==============================================================================
    # Package results
    # ==============================================================================
    output_data = {
        "updated_orbital_vectors": {name: vec.tolist() for name, vec in atom_orbital_vectors.items()},
        "added_orbitals": added_orbitals_dict,
        "representations_on_active_orbitals": {name: matrices.tolist() for name, matrices in repr_on_active_orbitals.items()}
    }

    return output_data