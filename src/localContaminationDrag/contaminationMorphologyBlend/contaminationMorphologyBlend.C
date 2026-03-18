/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           |
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/

#include "contaminationMorphologyBlend.H"
#include "addToRunTimeSelectionTable.H"
#include "boundBox.H"
#include "fvMesh.H"

namespace Foam
{
namespace dragModels
{
    defineTypeNameAndDebug(contaminationMorphologyBlend, 0);
    addToRunTimeSelectionTable(dragModel, contaminationMorphologyBlend, dictionary);
}
}


Foam::dragModels::contaminationMorphologyBlend::contaminationMorphologyBlend
(
    const dictionary& dict,
    const phaseInterface& interface,
    const bool registerObject
)
:
    dispersedDragModel(dict, interface, registerObject),
    A_("A", dimless, dict.lookupOrDefault<scalar>("A", 24.0)),
    diameterClean_
    (
        "diameterClean",
        dimLength,
        dict.lookupOrDefault<scalar>("diameterClean", 0.0030)
    ),
    diameterContaminated_
    (
        "diameterContaminated",
        dimLength,
        dict.lookupOrDefault<scalar>("diameterContaminated", 0.0044)
    ),
    slipClean_
    (
        "slipClean",
        dimVelocity,
        dict.lookupOrDefault<scalar>("slipClean", 0.16)
    ),
    slipContaminated_
    (
        "slipContaminated",
        dimVelocity,
        dict.lookupOrDefault<scalar>("slipContaminated", 0.26)
    ),
    alphaContaminated_
    (
        "alphaContaminated",
        dimless,
        dict.lookupOrDefault<scalar>("alphaContaminated", 0.012)
    ),
    eotvosClean_
    (
        "eotvosClean",
        dimless,
        dict.lookupOrDefault<scalar>("eotvosClean", 1.0)
    ),
    eotvosContaminated_
    (
        "eotvosContaminated",
        dimless,
        dict.lookupOrDefault<scalar>("eotvosContaminated", 4.0)
    ),
    wallBandFraction_(dict.lookupOrDefault<scalar>("wallBandFraction", 0.18)),
    distributorDecayFraction_(dict.lookupOrDefault<scalar>("distributorDecayFraction", 0.22)),
    freeSurfaceBandFraction_(dict.lookupOrDefault<scalar>("freeSurfaceBandFraction", 0.16)),
    cleanLowerFraction_(dict.lookupOrDefault<scalar>("cleanLowerFraction", 0.86)),
    contaminatedUpperFraction_(dict.lookupOrDefault<scalar>("contaminatedUpperFraction", 1.12)),
    chiGain_(dict.lookupOrDefault<scalar>("chiGain", 1.0)),
    shapeResponseScale_(dict.lookupOrDefault<scalar>("shapeResponseScale", 1.0)),
    filterStrength_(dict.lookupOrDefault<scalar>("filterStrength", 0.0)),
    filterCellRatioThreshold_(dict.lookupOrDefault<scalar>("filterCellRatioThreshold", 1.10)),
    filterCellRatioFull_(dict.lookupOrDefault<scalar>("filterCellRatioFull", 0.75))
{}


Foam::dragModels::contaminationMorphologyBlend::~contaminationMorphologyBlend()
{}


Foam::tmp<Foam::volScalarField>
Foam::dragModels::contaminationMorphologyBlend::clamp01(tmp<volScalarField> field) const
{
    field.ref().max(0.0);
    field.ref().min(1.0);
    return field;
}


Foam::tmp<Foam::volScalarField>
Foam::dragModels::contaminationMorphologyBlend::schillerNaumannCdRe() const
{
    const volScalarField Re(interface_.Re());

    return
        neg(Re - 1000)*24*(1.0 + 0.15*pow(Re, 0.687))
      + pos0(Re - 1000)*0.44*Re;
}


Foam::tmp<Foam::volScalarField>
Foam::dragModels::contaminationMorphologyBlend::tomiyamaCdRe() const
{
    const volScalarField Re(interface_.Re());
    const volScalarField Eo(interface_.Eo());

    return
        max
        (
            A_
           *min
            (
                (1 + 0.15*pow(Re, 0.687)),
                scalar(3)
            ),
            8*Eo*Re/(3*Eo + 12)
        );
}


Foam::tmp<Foam::volScalarField>
Foam::dragModels::contaminationMorphologyBlend::ishiiZuberCdRe() const
{
    const volScalarField Re(interface_.Re());
    const volScalarField Eo(interface_.Eo());

    const volScalarField mud(interface_.dispersed().fluidThermo().mu());
    const volScalarField muc(interface_.continuous().fluidThermo().mu());

    const volScalarField muStar((mud + 0.4*muc)/(mud + muc));

    const volScalarField muMix
    (
        muc*pow(max(1 - interface_.dispersed(), scalar(1e-3)), -2.5*muStar)
    );

    const volScalarField ReM(Re*muc/muMix);
    const volScalarField CdRe
    (
        pos0(1000 - ReM)*24*(1 + 0.1*pow(ReM, 0.75))
      + neg(1000 - ReM)*0.44*ReM
    );

    volScalarField F((muc/muMix)*sqrt(1 - interface_.dispersed()));
    F.max(1e-3);

    const volScalarField Ealpha((1 + 17.67*pow(F, 0.8571428))/(18.67*F));

    const volScalarField CdReEllipse(Ealpha*0.6666*sqrt(Eo)*Re);

    return
        pos0(CdReEllipse - CdRe)
       *min(CdReEllipse, Re*sqr(1 - interface_.dispersed())*2.66667)
      + neg(CdReEllipse - CdRe)*CdRe;
}


Foam::tmp<Foam::volScalarField>
Foam::dragModels::contaminationMorphologyBlend::CdRe() const
{
    const fvMesh& mesh(interface_.dispersed().mesh());
    const boundBox bounds(mesh.points(), false);
    const volVectorField& centres = mesh.C();
    const volScalarField alpha(interface_.dispersed());
    const volScalarField diameter(interface_.dispersed().d());
    const volScalarField eotvos(interface_.Eo());
    volScalarField cellSize
    (
        IOobject
        (
            "cellSize",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        mesh,
        dimensionedScalar("zero", dimLength, 0.0)
    );
    cellSize.primitiveFieldRef() = cbrt(mesh.V());
    cellSize.correctBoundaryConditions();
    const dimensionedScalar nuWater("nuWater", sqr(dimLength)/dimTime, 1.0e-6);
    const dimensionedScalar dMin("dMin", dimLength, 1.0e-6);
    const volScalarField slip(interface_.Re()*nuWater/max(diameter, dMin));

    const scalar width = max(bounds.max().x() - bounds.min().x(), SMALL);
    const scalar height = max(bounds.max().y() - bounds.min().y(), SMALL);
    const dimensionedScalar xMin("xMin", dimLength, bounds.min().x());
    const dimensionedScalar xMax("xMax", dimLength, bounds.max().x());
    const dimensionedScalar yMin("yMin", dimLength, bounds.min().y());
    const dimensionedScalar yMax("yMax", dimLength, bounds.max().y());
    const dimensionedScalar wallBand
    (
        "wallBand",
        dimLength,
        max(wallBandFraction_*width, SMALL)
    );
    const dimensionedScalar distributorDecay
    (
        "distributorDecay",
        dimLength,
        max(distributorDecayFraction_*height, SMALL)
    );
    const dimensionedScalar freeSurfaceBand
    (
        "freeSurfaceBand",
        dimLength,
        max(freeSurfaceBandFraction_*height, SMALL)
    );

    const volScalarField diameterIndicator
    (
        IOobject
        (
            "diameterIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01((diameter - diameterClean_)/(diameterContaminated_ - diameterClean_))
    );
    const volScalarField slipIndicator
    (
        IOobject
        (
            "slipIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01((slip - slipClean_)/(slipContaminated_ - slipClean_))
    );
    const volScalarField alphaIndicator
    (
        IOobject
        (
            "alphaIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01(alpha/alphaContaminated_)
    );
    const volScalarField eotvosIndicator
    (
        IOobject
        (
            "eotvosIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01((eotvos - eotvosClean_)/(eotvosContaminated_ - eotvosClean_))
    );
    const volScalarField wallIndicator
    (
        IOobject
        (
            "wallIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01
        (
            scalar(1)
          - min
            (
                centres.component(vector::X) - xMin,
                xMax - centres.component(vector::X)
            )/wallBand
        )
    );
    const volScalarField distributorIndicator
    (
        IOobject
        (
            "distributorIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01
        (
            scalar(1)
          - (centres.component(vector::Y) - yMin)/distributorDecay
        )
    );
    const volScalarField freeSurfaceIndicator
    (
        IOobject
        (
            "freeSurfaceIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01
        (
            scalar(1)
          - (yMax - centres.component(vector::Y))/freeSurfaceBand
        )
    );

    const volScalarField flowIndicator
    (
        IOobject
        (
            "flowIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        0.5*(slipIndicator + alphaIndicator)
    );
    const volScalarField morphologyIndicator
    (
        IOobject
        (
            "morphologyIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        0.5*(diameterIndicator + eotvosIndicator)
    );
    const scalar weightedSum =
        0.18
      + 0.22*shapeResponseScale_
      + 0.18
      + 0.16
      + 0.14;
    const volScalarField chi
    (
        IOobject
        (
            "chi",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01
        (
            chiGain_
           *(
                0.18*flowIndicator
              + 0.22*shapeResponseScale_*morphologyIndicator
              + 0.18*wallIndicator
              + 0.16*distributorIndicator
              + 0.14*freeSurfaceIndicator
            )/weightedSum
        )
    );
    const volScalarField filterCellIndicator
    (
        IOobject
        (
            "filterCellIndicator",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01
        (
            (
                dimensionedScalar("filterRatioThreshold", dimless, filterCellRatioThreshold_)
              - cellSize/max(diameter, dMin)
            )
           /max
            (
                dimensionedScalar
                (
                    "filterRatioSpan",
                    dimless,
                    filterCellRatioThreshold_ - filterCellRatioFull_
                ),
                dimensionedScalar("filterRatioTiny", dimless, SMALL)
            )
        )
    );
    const volScalarField filterActivation
    (
        IOobject
        (
            "filterActivation",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01(0.45*alphaIndicator + 0.25*wallIndicator + 0.20*freeSurfaceIndicator + 0.10*distributorIndicator)
    );
    const volScalarField regularizationTarget
    (
        IOobject
        (
            "regularizationTarget",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        clamp01(0.55*flowIndicator + 0.45*morphologyIndicator)
    );
    const volScalarField chiField
    (
        IOobject
        (
            "chiField",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        (dimensionedScalar("one", dimless, 1.0) - filterStrength_*filterCellIndicator*filterActivation)*chi
      + filterStrength_*filterCellIndicator*filterActivation*regularizationTarget
    );

    const volScalarField cdReIshii
    (
        IOobject
        (
            "cdReIshii",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        ishiiZuberCdRe()
    );
    const volScalarField cdReTomiyama
    (
        IOobject
        (
            "cdReTomiyama",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        tomiyamaCdRe()
    );
    const volScalarField cdReSchiller
    (
        IOobject
        (
            "cdReSchiller",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        schillerNaumannCdRe()
    );

    const dimensionedScalar cleanLower("cleanLower", dimless, cleanLowerFraction_);
    const dimensionedScalar contaminatedUpper("contaminatedUpper", dimless, contaminatedUpperFraction_);
    const volScalarField cleanLimit
    (
        IOobject
        (
            "cleanLimit",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        max
        (
            min(cdReTomiyama, cdReIshii),
            cleanLower*cdReIshii
        )
    );
    const volScalarField contaminatedLimit
    (
        IOobject
        (
            "contaminatedLimit",
            mesh.time().name(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        min
        (
            max(cdReSchiller, cdReIshii),
            contaminatedUpper*cdReIshii
        )
    );

    const dimensionedScalar one("one", dimless, 1.0);
    return (one - chiField)*cleanLimit + chiField*contaminatedLimit;
}


// ************************************************************************* //
