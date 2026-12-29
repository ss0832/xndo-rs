// SPDX-License-Identifier: GPL-3.0-or-later

//! Molecular geometry and XYZ I/O for non-periodic calculations.
//!
//! Positions are stored in **Bohr** internally. `from_xyz_*` reads Angstrom by
//! default (the XYZ convention) and converts on input.

use crate::constants::ANGSTROM_TO_BOHR;
use crate::error::{Result, XndoError};
use crate::math::Vec3;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Atom {
    pub z: u8,
    /// Position in Bohr.
    pub position: Vec3,
}

#[derive(Clone, Debug)]
pub struct Molecule {
    pub atoms: Vec<Atom>,
    /// Total molecular charge (electrons removed = positive).
    pub charge: f64,
    /// Spin multiplicity (2S+1). 1 = closed-shell singlet.
    pub multiplicity: usize,
}

impl Molecule {
    pub fn new(atoms: Vec<Atom>) -> Self {
        Self {
            atoms,
            charge: 0.0,
            multiplicity: 1,
        }
    }

    pub fn with_charge(mut self, charge: f64) -> Self {
        self.charge = charge;
        self
    }

    /// Set the spin multiplicity `2S + 1`. Zero is stored as given and
    /// refused by every engine, as the same value in the options is.
    pub fn with_multiplicity(mut self, multiplicity: usize) -> Self {
        self.multiplicity = multiplicity;
        self
    }

    pub fn len(&self) -> usize {
        self.atoms.len()
    }
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    /// Sum of atomic numbers (used to derive the electron count).
    pub fn total_nuclear_charge(&self) -> u32 {
        self.atoms.iter().map(|a| a.z as u32).sum()
    }

    pub fn from_xyz_file(path: impl AsRef<Path>, charge: f64) -> Result<Self> {
        Self::from_xyz_str(&fs::read_to_string(path)?, charge)
    }

    /// Parse a standard XYZ block. Coordinates are Angstrom and converted to Bohr.
    pub fn from_xyz_str(text: &str, charge: f64) -> Result<Self> {
        let mut lines = text.lines();
        let natoms_line = lines
            .next()
            .ok_or_else(|| XndoError::InvalidInput("empty XYZ".to_string()))?;
        let natoms = natoms_line.trim().parse::<usize>().map_err(|_| {
            XndoError::InvalidInput(format!("invalid XYZ atom count: {natoms_line}"))
        })?;
        let _comment = lines.next().unwrap_or_default();
        let mut atoms = Vec::with_capacity(natoms);
        for idx in 0..natoms {
            let line_no = idx + 3;
            let line = lines
                .next()
                .ok_or_else(|| XndoError::InvalidInput(format!("XYZ ended before atom {idx}")))?;
            let parts = line.split_whitespace().collect::<Vec<_>>();
            if parts.len() < 4 {
                return Err(XndoError::InvalidInput(format!(
                    "XYZ line {line_no} has fewer than 4 fields"
                )));
            }
            let z = symbol_to_z(parts[0]).ok_or_else(|| {
                XndoError::InvalidInput(format!("unknown element on line {line_no}: {}", parts[0]))
            })?;
            let position = Vec3::new(
                parse_f64(parts[1], line_no)?,
                parse_f64(parts[2], line_no)?,
                parse_f64(parts[3], line_no)?,
            ) * ANGSTROM_TO_BOHR;
            atoms.push(Atom { z, position });
        }
        Ok(Self {
            atoms,
            charge,
            multiplicity: 1,
        })
    }
}

/// Smallest interatomic distance, in Bohr, below which two atoms are treated as
/// sitting on the same point. Every engine's two-centre integrals and core-core
/// terms are singular there, so the calculation is refused rather than returning
/// whatever a singular formula happens to evaluate to.
pub(crate) const COINCIDENT_ATOMS_BOHR: f64 = 1.0e-6;

impl Molecule {
    /// The checks every engine applies to its input geometry before it builds a
    /// basis: at least one atom, finite coordinates, a finite charge, and no two
    /// atoms on the same point.
    pub(crate) fn validate_geometry(&self) -> Result<()> {
        if self.atoms.is_empty() {
            return Err(XndoError::InvalidInput("molecule has no atoms".to_string()));
        }
        for (i, atom) in self.atoms.iter().enumerate() {
            let p = atom.position;
            if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
                return Err(XndoError::InvalidInput(format!(
                    "atom {i} has a non-finite coordinate"
                )));
            }
        }
        for i in 0..self.atoms.len() {
            for j in i + 1..self.atoms.len() {
                let d = (self.atoms[j].position - self.atoms[i].position).norm();
                if d < COINCIDENT_ATOMS_BOHR {
                    return Err(XndoError::InvalidInput(format!(
                        "coincident atoms {i} and {j}"
                    )));
                }
            }
        }
        if !self.charge.is_finite() {
            return Err(XndoError::InvalidInput(format!(
                "molecular charge must be finite, got {}",
                self.charge
            )));
        }
        Ok(())
    }
}

/// Reconcile the charge and multiplicity carried by a [`Molecule`] with the ones
/// carried by an engine's options.
///
/// Each side counts as set when it differs from its default (charge 0,
/// multiplicity 1). A value set on only one side is used; both set and different
/// is an error. Every engine goes through this, so the same `Molecule` describes
/// the same electronic state whichever method runs it.
pub(crate) fn resolve_charge_multiplicity(
    molecule: &Molecule,
    option_charge: f64,
    option_multiplicity: usize,
) -> Result<(f64, usize)> {
    molecule.validate_geometry()?;
    if !option_charge.is_finite() {
        return Err(XndoError::InvalidInput(format!(
            "charge must be finite, got {option_charge}"
        )));
    }
    let charge = reconcile_scalar_metadata("charge", molecule.charge, option_charge, 0.0, 1.0e-12)?;
    let multiplicity = reconcile_usize_metadata(
        "multiplicity",
        molecule.multiplicity,
        option_multiplicity,
        1,
    )?;
    if multiplicity < 1 {
        return Err(XndoError::InvalidInput(
            "multiplicity must be >= 1".to_string(),
        ));
    }
    Ok((charge, multiplicity))
}

pub(crate) fn reconcile_scalar_metadata(
    name: &str,
    molecule_value: f64,
    option_value: f64,
    default: f64,
    tolerance: f64,
) -> Result<f64> {
    let molecule_set = (molecule_value - default).abs() > tolerance;
    let option_set = (option_value - default).abs() > tolerance;
    if molecule_set && option_set && (molecule_value - option_value).abs() > tolerance {
        return Err(XndoError::InvalidInput(format!(
            "conflicting {name}: molecule={molecule_value}, options={option_value}"
        )));
    }
    Ok(if option_set {
        option_value
    } else {
        molecule_value
    })
}

pub(crate) fn reconcile_usize_metadata(
    name: &str,
    molecule_value: usize,
    option_value: usize,
    default: usize,
) -> Result<usize> {
    let molecule_set = molecule_value != default;
    let option_set = option_value != default;
    if molecule_set && option_set && molecule_value != option_value {
        return Err(XndoError::InvalidInput(format!(
            "conflicting {name}: molecule={molecule_value}, options={option_value}"
        )));
    }
    Ok(if option_set {
        option_value
    } else {
        molecule_value
    })
}

/// Mass-weighted centre of the molecule (Bohr), with OpenMOPAC's atomic masses.
///
/// A charged molecule's dipole depends on the origin it is measured from, so it
/// is reported about this point, which is where OpenMOPAC measures it: shifting
/// the molecule rigidly then leaves the reported dipole unchanged.
pub(crate) fn center_of_mass(molecule: &Molecule) -> Vec3 {
    let table = crate::data_tables::element_data_cached();
    let mut total = 0.0;
    let mut c = Vec3::zero();
    for atom in &molecule.atoms {
        let m = table.get(atom.z as usize).map(|e| e.mass).unwrap_or(0.0);
        c += atom.position * m;
        total += m;
    }
    if total > 0.0 {
        c * (1.0 / total)
    } else {
        Vec3::zero()
    }
}

/// Move a dipole measured about the coordinate origin to the centre of mass:
/// `mu_c = mu_0 - Q R_c`, with `Q` the net charge in e. A no-op for a neutral
/// molecule, whose dipole does not depend on the origin.
pub(crate) fn dipole_about_center_of_mass(molecule: &Molecule, net_charge: f64, mu: Vec3) -> Vec3 {
    if net_charge.abs() < 1.0e-8 {
        return mu;
    }
    mu - center_of_mass(molecule) * net_charge
}

fn parse_f64(token: &str, line: usize) -> Result<f64> {
    token.parse::<f64>().map_err(|_| XndoError::Parse {
        line,
        message: format!("invalid floating point value: {token}"),
    })
}

pub fn symbol_to_z(sym: &str) -> Option<u8> {
    if let Ok(z) = sym.parse::<u8>() {
        // Atomic numbers 1 to 118, as the symbols.
        return (1..=118).contains(&z).then_some(z);
    }
    if sym.trim().is_empty() {
        return None;
    }
    let s = normalize_symbol(sym);
    ELEMENTS
        .iter()
        .position(|&x| x == s.as_str())
        .map(|i| i as u8)
}

pub fn z_to_symbol(z: u8) -> Option<&'static str> {
    ELEMENTS.get(z as usize).copied().filter(|s| !s.is_empty())
}

fn normalize_symbol(sym: &str) -> String {
    let mut chars = sym.chars();
    match chars.next() {
        Some(first) => {
            let mut out = String::new();
            out.push(first.to_ascii_uppercase());
            for c in chars {
                out.push(c.to_ascii_lowercase());
            }
            out
        }
        None => String::new(),
    }
}

/// IUPAC element symbols, indexed by atomic number (1 to 118).
///
/// Until v1.0.0 the entries from 98 on were MOPAC's internal pseudo-atom
/// labels ("Mi", "XX", "Tv", ...), so "Cf" was refused and "Mi" read as Z=98.
pub const ELEMENTS: [&str; 119] = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Bounded proof (`cargo kani`): every atomic number maps to a symbol or to
/// nothing, without indexing out of the table.
#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn z_to_symbol_is_total() {
        let z: u8 = kani::any();
        let symbol = z_to_symbol(z);
        assert!(symbol.is_some() == (1..=118).contains(&z));
    }
}
