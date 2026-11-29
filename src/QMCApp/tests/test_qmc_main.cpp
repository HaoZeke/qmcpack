//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2026 QMCPACK developers.
//
// File developed by: Ye Luo, yeluo@anl.gov, Argonne National Laboratory
//
// File created by: Ye Luo, yeluo@anl.gov, Argonne National Laboratory
//////////////////////////////////////////////////////////////////////////////////////

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <filesystem>
#include <memory>
#include "Message/Communicate.h"
#include "Message/UniformCommunicateError.h"
#include "QMCApp/QMCMain.h"
#include "OhmmsData/Libxml2Doc.h"

namespace qmcplusplus
{

class TestQMCMain : public QMCMain
{
public:
  using QMCMain::QMCMain;

  void pushDocString(const std::string& xml_str)
  {
    auto doc = std::make_unique<Libxml2Document>();
    REQUIRE(doc->parseFromString(xml_str));
    xml_doc_stack_.push(doc.release());
  }
};

TEST_CASE("QMCMain validateXML exceptions", "[qmcapp]")
{
  Communicate& c(*OHMMS::Controller);

  SECTION("include tag missing href attribute")
  {
    TestQMCMain qmc(c);
    qmc.pushDocString("<simulation><include/></simulation>");
    CHECK_THROWS_MATCHES(qmc.validateXML(), UniformCommunicateError,
                         Catch::Matchers::Message(R"(tag "include" must include an "href" attribute.)"));
  }

  SECTION("include tag invalid XML document")
  {
    TestQMCMain qmc(c);
    qmc.pushDocString(R"(<simulation><include href="nonexistent_include_file.xml"/></simulation>)");
    CHECK_THROWS_MATCHES(qmc.validateXML(), UniformCommunicateError,
                         Catch::Matchers::Message("Invalid XML document"));
  }

  SECTION("missing particleset")
  {
    TestQMCMain qmc(c);
    qmc.pushDocString("<simulation><project id=\"test\" series=\"0\"/></simulation>");
    CHECK_THROWS_MATCHES(qmc.validateXML(), UniformCommunicateError,
                         Catch::Matchers::Message("QMCMain::validateXML. Illegal input. Missing particleset."));
  }

  SECTION("missing wavefunction")
  {
    TestQMCMain qmc(c);
    const char* input = R"(<simulation>
      <project id="test" series="0"/>
      <particleset name="e" size="1">
        <group name="u">
          <parameter name="charge">-1</parameter>
        </group>
      </particleset>
    </simulation>)";
    qmc.pushDocString(input);
    CHECK_THROWS_MATCHES(qmc.validateXML(), UniformCommunicateError,
                         Catch::Matchers::Message("QMCMain::validateXML. Illegal input. Missing wavefunction."));
  }

  SECTION("missing Hamiltonian")
  {
    TestQMCMain qmc(c);
    const char* input = R"(<simulation>
      <project id="test" series="0"/>
      <particleset name="e" size="1">
        <group name="u">
          <parameter name="charge">-1</parameter>
        </group>
      </particleset>
      <wavefunction target="e" name="psi0"/>
    </simulation>)";
    qmc.pushDocString(input);
    CHECK_THROWS_MATCHES(qmc.validateXML(), UniformCommunicateError,
                         Catch::Matchers::Message("QMCMain::validateXML. Illegal input. Missing Hamiltonian."));
  }

  SECTION("multiple global estimators nodes")
  {
    TestQMCMain qmc(c);
    const char* input = R"(<simulation>
      <qmcsystem>
        <estimators/>
        <estimators/>
      </qmcsystem>
    </simulation>)";
    qmc.pushDocString(input);
    CHECK_THROWS_MATCHES(qmc.validateXML(), UniformCommunicateError,
                         Catch::Matchers::Message("QMCMain::validateXML. Illegal Input, only one global <estimators> node is permitted"));
  }
}

TEST_CASE("QMCMain executeFurtherQMCSection", "[qmcapp]")
{
  Communicate& c(*OHMMS::Controller);

  // The helium atom of examples/molecules/He/he_simple.xml without a <qmc/> section.
  const char* system_input = R"(<simulation>
    <project id="further" series="0">
      <parameter name="driver_version">batched</parameter>
    </project>
    <random seed="29"/>
    <particleset name="ion0" size="1">
      <group name="He">
        <parameter name="charge">2</parameter>
      </group>
      <attrib name="position" datatype="posArray">
        0.0 0.0 0.0
      </attrib>
    </particleset>
    <particleset name="e" random="yes" randomsrc="ion0">
      <group name="u" size="1">
        <parameter name="charge">-1</parameter>
      </group>
      <group name="d" size="1">
        <parameter name="charge">-1</parameter>
      </group>
    </particleset>
    <wavefunction name="psi0" target="e">
      <jastrow name="Jee" type="Two-Body" function="pade">
        <correlation speciesA="u" speciesB="d">
          <var id="jud_b" name="B">0.821683</var>
        </correlation>
      </jastrow>
      <determinantset type="MO" key="STO" transform="no" source="ion0">
        <basisset>
          <atomicBasisSet type="STO" elementType="He">
            <basisGroup rid="R0" n="1" l="0" m="0" type="Slater">
              <radfunc exponent="2.0"/>
            </basisGroup>
          </atomicBasisSet>
        </basisset>
        <slaterdeterminant>
          <determinant id="updet" spin="1" size="1"/>
          <determinant id="downdet" spin="-1" size="1"/>
        </slaterdeterminant>
      </determinantset>
    </wavefunction>
    <hamiltonian name="h0" type="generic" target="e">
      <pairpot name="ElecElec" type="coulomb" source="e" target="e"/>
      <pairpot name="Coulomb" type="coulomb" source="ion0" target="e"/>
    </hamiltonian>
  </simulation>)";

  const char* vmc_section = R"(<qmc method="vmc" target="e">
    <parameter name="total_walkers">4</parameter>
    <parameter name="blocks">2</parameter>
    <parameter name="steps">4</parameter>
    <parameter name="warmupsteps">2</parameter>
    <parameter name="timestep">0.1</parameter>
  </qmc>)";

  TestQMCMain qmc(c);
  qmc.pushDocString(system_input);
  REQUIRE(qmc.execute());

  SECTION("a node that is not a qmc section is refused")
  {
    Libxml2Document doc;
    REQUIRE(doc.parseFromString("<loop max=\"2\"/>"));
    CHECK_THROWS_MATCHES(qmc.executeFurtherQMCSection(doc.getRoot()), UniformCommunicateError,
                         Catch::Matchers::Message(
                             "QMCMain::executeFurtherQMCSection takes a <qmc/> node, got <loop/>"));
  }

  SECTION("two sections run on the objects execute() built")
  {
    for (const char* series : {"further.s000.scalar.dat", "further.s001.scalar.dat"})
    {
      Libxml2Document doc;
      REQUIRE(doc.parseFromString(vmc_section));
      CHECK(qmc.executeFurtherQMCSection(doc.getRoot()));
      if (c.rank() == 0)
        CHECK(std::filesystem::exists(series));
    }
  }
}

} // namespace qmcplusplus
