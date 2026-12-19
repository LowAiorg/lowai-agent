cmake_minimum_required(VERSION 3.16)
project(genesys_da_qt VERSION 0.1.21 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
find_package(Qt6 6.4 REQUIRED COMPONENTS Core Widgets)
add_library(genesys_da_qt_core src/backend.cpp src/backend.h src/conversations.cpp src/conversations.h src/message_content.cpp src/message_content.h src/file_tools.cpp src/file_tools.h src/tool_proposal.cpp src/tool_proposal.h src/agent_tools.cpp src/agent_tools.h)
target_link_libraries(genesys_da_qt_core PUBLIC Qt6::Core)
target_include_directories(genesys_da_qt_core PUBLIC src)
target_compile_definitions(genesys_da_qt_core PUBLIC GENESYS_VERSION="${PROJECT_VERSION}")
add_library(genesys_da_qt_widgets src/model_dialog.cpp src/model_dialog.h)
target_link_libraries(genesys_da_qt_widgets PUBLIC Qt6::Widgets)
target_include_directories(genesys_da_qt_widgets PUBLIC src)
add_executable(genesys-da-dictate src/dictation_main.cpp)
target_link_libraries(genesys-da-dictate PRIVATE Qt6::Core)
add_executable(genesys-da-qt src/main.cpp assets/genesys-da.qrc)
set_target_properties(genesys-da-qt PROPERTIES OUTPUT_NAME genesys-da)
add_dependencies(genesys-da-qt genesys-da-dictate)
target_link_libraries(genesys-da-qt PRIVATE genesys_da_qt_core genesys_da_qt_widgets Qt6::Widgets)
include(CTest)
# Los dos ejecutables forman parte de la instalación. Avisar al reutilizar
# una configuración antigua que desactivaba el motor de Genesys Desktop Agent.
if((DEFINED GENESYS_BUILD_CPP_ENGINE AND NOT GENESYS_BUILD_CPP_ENGINE) OR
   (DEFINED GENESYS_ENABLE_INFERENCE_ENGINE AND NOT GENESYS_ENABLE_INFERENCE_ENGINE))
    message(FATAL_ERROR "Genesys Desktop Agent requiere su inference-engine integrado.")
endif()
add_subdirectory(engine)
target_link_libraries(genesys-da-qt PRIVATE genesys-da-engine-settings)
target_compile_definitions(genesys-da-qt PRIVATE GENESYS_UI_MV2=1)
add_dependencies(genesys-da-qt genesys-da-inference-engine genesys-da-engine-cpp genesys-da-model-download genesys-da-mv2-inspect)
set(GENESYS_MEMVID_BINARY "" CACHE FILEPATH "Sidecar genesys-da-memvid para memoria Memvid")
install(TARGETS genesys-da-inference-engine genesys-da-engine-cpp genesys-da-model-download genesys-da-mv2-inspect
    RUNTIME DESTINATION bin)
if(GENESYS_MEMVID_BINARY)
    install(PROGRAMS "${GENESYS_MEMVID_BINARY}" DESTINATION bin)
endif()
install(FILES third_party/inference-engine/LICENSE third_party/inference-engine/ORIGIN
    DESTINATION share/doc/genesys-da/inference-engine)
install(FILES ../memvid-agent-core/llama-cpp-turboquant/LICENSE
    DESTINATION share/doc/genesys-da RENAME LICENSE-llama.cpp)
install(TARGETS genesys-da-qt genesys-da-dictate RUNTIME DESTINATION bin)
install(FILES assets/genesys-avatar-found.png DESTINATION share/genesys-da RENAME genesys-da.png)
install(FILES ../docs/SDD-MAESTRO.md ../docs/SDD-PENDIENTES.md ../docs/SDD-AGENTE.md
    ../docs/REGISTRO-HISTORICO.md ../docs/SMOLLM3-OPENCL.md ../docs/DEEPSEEK-V2.md ../LICENSE
    DESTINATION share/doc/genesys-da)
install(DIRECTORY ../docs/evidencias DESTINATION share/doc/genesys-da)
if(BUILD_TESTING)
    find_package(Qt6 6.4 REQUIRED COMPONENTS Test)
    add_executable(backend-test tests/backend_test.cpp)
    target_link_libraries(backend-test PRIVATE genesys_da_qt_core Qt6::Test)
    add_test(NAME backend COMMAND backend-test)
    add_executable(conversations-test tests/conversations_test.cpp)
    target_link_libraries(conversations-test PRIVATE genesys_da_qt_core genesys-da-engine-settings Qt6::Test)
    add_test(NAME conversations COMMAND conversations-test)
    add_executable(message-content-test tests/message_content_test.cpp)
    target_link_libraries(message-content-test PRIVATE genesys_da_qt_core Qt6::Test)
    add_test(NAME message-content COMMAND message-content-test)
    add_executable(file-tools-test tests/file_tools_test.cpp)
    target_link_libraries(file-tools-test PRIVATE genesys_da_qt_core Qt6::Test)
    add_test(NAME file-tools COMMAND file-tools-test)
    add_executable(tool-proposal-test tests/tool_proposal_test.cpp)
    target_link_libraries(tool-proposal-test PRIVATE genesys_da_qt_core Qt6::Test)
    add_test(NAME tool-proposal COMMAND tool-proposal-test)
    add_executable(agent-tools-test tests/agent_tools_test.cpp)
    target_link_libraries(agent-tools-test PRIVATE genesys_da_qt_core Qt6::Test)
    add_test(NAME agent-tools COMMAND agent-tools-test)
    add_executable(chat-render-test tests/chat_render_test.cpp assets/genesys-da.qrc)
    target_link_libraries(chat-render-test PRIVATE genesys_da_qt_core genesys_da_qt_widgets Qt6::Widgets Qt6::Test)
    add_dependencies(chat-render-test genesys-da-inference-engine genesys-da-engine-cpp)
    add_test(NAME chat-render COMMAND chat-render-test)
    set_tests_properties(chat-render PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen;GENESYS_AUTO_MODEL=0")
    add_executable(model-dialog-test tests/model_dialog_test.cpp)
    target_link_libraries(model-dialog-test PRIVATE genesys_da_qt_widgets Qt6::Test)
    add_test(NAME model-dialog COMMAND model-dialog-test)
    set_tests_properties(model-dialog PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
    add_executable(real-model-test tests/real_model_test.cpp)
    target_link_libraries(real-model-test PRIVATE genesys_da_qt_core Qt6::Test)
    add_test(NAME real-model COMMAND real-model-test)
    target_link_libraries(chat-render-test PRIVATE genesys-da-engine-settings)
    target_compile_definitions(chat-render-test PRIVATE GENESYS_UI_MV2=1)
    add_executable(engine-protocol-test tests/engine_protocol_test.cpp)
    target_link_libraries(engine-protocol-test PRIVATE Qt6::Core Qt6::Test)
    add_test(NAME engine-protocol COMMAND engine-protocol-test $<TARGET_FILE:genesys-da-engine-cpp>)
    add_test(NAME engine-protocol-inference COMMAND engine-protocol-test $<TARGET_FILE:genesys-da-inference-engine>)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME inference-engine-chat COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/inference_engine_smoke.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-rewind COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/rewind_equivalence.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-memory COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory_recall.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-switch COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/conversation_switch.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-cancel COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cancel_generation.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-full-context COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/rewind_full_context.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-rewind-matrix COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/rewind_matrix.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        foreach(backend cpu opencl_gen9)
            add_test(NAME inference-deepseek-v2-${backend} COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/deepseek_v2.py"
                $<TARGET_FILE:genesys-da-inference-engine> --backend ${backend})
            set_tests_properties(inference-deepseek-v2-${backend} PROPERTIES
                SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
        endforeach()
        add_test(NAME inference-engine-speculative COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/speculative.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-rank COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/mv2_rank.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-dspark COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/dspark.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-dspark-opencl COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/dspark.py"
            $<TARGET_FILE:genesys-da-inference-engine> --backend opencl_gen9
            --draft-backend opencl --max-tokens 16)
        add_test(NAME auto-model COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/auto_model.py" $<TARGET_FILE:genesys-da-qt>)
        set_tests_properties(auto-model PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
        add_test(NAME inference-engine-backend-auto COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend_auto.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-prime COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory_prime.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-cache-points COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache_points.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
        add_test(NAME inference-engine-real-docs COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/knowledge_real_eval.py"
            $<TARGET_FILE:genesys-da-inference-engine>)
    endif()
    add_executable(engine-settings-test tests/engine_settings_test.cpp)
    target_link_libraries(engine-settings-test PRIVATE genesys-da-engine-settings Qt6::Test)
    add_test(NAME engine-settings COMMAND engine-settings-test)
    add_executable(engine-knowledge-test tests/engine_knowledge_test.cpp)
    target_link_libraries(engine-knowledge-test PRIVATE genesys-da-engine-settings Qt6::Test)
    target_compile_definitions(engine-knowledge-test PRIVATE
        GENESYS_SOURCE_DIR="${CMAKE_SOURCE_DIR}/..")
    add_test(NAME engine-knowledge COMMAND engine-knowledge-test)
    add_executable(engine-catalog-test tests/engine_catalog_test.cpp)
    target_link_libraries(engine-catalog-test PRIVATE genesys-da-engine-settings Qt6::Test)
    add_test(NAME engine-catalog COMMAND engine-catalog-test)
    add_executable(engine-indexer-test tests/engine_indexer_test.cpp)
    target_link_libraries(engine-indexer-test PRIVATE genesys-da-engine-settings Qt6::Test)
    add_test(NAME engine-indexer COMMAND engine-indexer-test)
    add_executable(repetition-test tests/repetition_test.cpp)
    target_link_libraries(repetition-test PRIVATE ihengine_core Qt6::Test)
    add_test(NAME repetition COMMAND repetition-test)
    add_executable(mv2-preflight-test tests/mv2_preflight_test.cpp)
    target_link_libraries(mv2-preflight-test PRIVATE genesys-da-engine-settings Qt6::Test)
    add_test(NAME mv2-preflight COMMAND mv2-preflight-test)
    add_executable(mv2-search-test tests/mv2_search_test.cpp)
    target_link_libraries(mv2-search-test PRIVATE genesys-da-engine-settings Qt6::Test)
    add_test(NAME mv2-search COMMAND mv2-search-test)
    add_executable(download-tool-test tests/download_tool_test.cpp)
    target_link_libraries(download-tool-test PRIVATE genesys-da-download-verify Qt6::Test)
    add_test(NAME download-tool COMMAND download-tool-test $<TARGET_FILE:genesys-da-model-download>)
endif()

install(FILES packaging/genesys-da.desktop DESTINATION share/applications)
install(FILES assets/genesys-avatar-found.png DESTINATION share/icons/hicolor/256x256/apps RENAME genesys-da.png)
install(FILES third_party/blake3/LICENSE_A2 third_party/blake3/LICENSE_A2LLVM
    third_party/blake3/LICENSE_CC0 DESTINATION share/doc/genesys-da/blake3)

option(GENESYS_ENABLE_DEB "Habilitar el empaquetado Debian de Genesys Desktop Agent" OFF)
if(GENESYS_ENABLE_DEB)
    set(CPACK_GENERATOR DEB)
    set(CPACK_PACKAGING_INSTALL_PREFIX "/usr")
    set(CPACK_PACKAGE_NAME genesys-da)
    set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
    set(CPACK_PACKAGE_CONTACT "Proyecto LowAI Agent")
    set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "LowAI Agent — asistente local de escritorio con inferencia y memoria privadas")
    set(CPACK_DEBIAN_PACKAGE_SECTION utils)
    set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
    set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)
    # El descargador usa el almacén TLS del sistema y requiere un backend TLS de Qt.
    set(CPACK_DEBIAN_PACKAGE_DEPENDS "ca-certificates, openssl, qt6-qpa-plugins, qt6-wayland")
    set(CPACK_DEBIAN_PACKAGE_SUGGESTS "speech-dispatcher, pulseaudio-utils, intel-opencl-icd, mesa-opencl-icd, bubblewrap, curl, git")
    set(CPACK_DEBIAN_PACKAGE_HOMEPAGE "https://github.com/LowAiorg/lowai-agent")
    set(CPACK_PACKAGE_CHECKSUM SHA256)
    include(CPack)
endif()
