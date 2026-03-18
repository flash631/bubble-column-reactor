/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           |
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

#ifndef contaminationMorphologyBlend_H
#define contaminationMorphologyBlend_H

#include "dispersedDragModel.H"

namespace Foam
{
namespace dragModels
{

class contaminationMorphologyBlend
:
    public dispersedDragModel
{
    dimensionedScalar A_;
    dimensionedScalar diameterClean_;
    dimensionedScalar diameterContaminated_;
    dimensionedScalar slipClean_;
    dimensionedScalar slipContaminated_;
    dimensionedScalar alphaContaminated_;
    dimensionedScalar eotvosClean_;
    dimensionedScalar eotvosContaminated_;
    scalar wallBandFraction_;
    scalar distributorDecayFraction_;
    scalar freeSurfaceBandFraction_;
    scalar cleanLowerFraction_;
    scalar contaminatedUpperFraction_;
    scalar chiGain_;
    scalar shapeResponseScale_;
    scalar filterStrength_;
    scalar filterCellRatioThreshold_;
    scalar filterCellRatioFull_;

    tmp<volScalarField> clamp01(tmp<volScalarField> field) const;
    tmp<volScalarField> schillerNaumannCdRe() const;
    tmp<volScalarField> tomiyamaCdRe() const;
    tmp<volScalarField> ishiiZuberCdRe() const;

public:
    TypeName("contaminationMorphologyBlend");

    contaminationMorphologyBlend
    (
        const dictionary& dict,
        const phaseInterface& interface,
        const bool registerObject
    );

    virtual ~contaminationMorphologyBlend();

    virtual tmp<volScalarField> CdRe() const;
};

} // End namespace dragModels
} // End namespace Foam

#endif
