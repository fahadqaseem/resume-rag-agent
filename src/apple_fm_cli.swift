import Foundation
import FoundationModels

struct Request: Decodable {
    let mode: String       // "check" | "generate" | "grade"
    let instructions: String?
    let prompt: String?
}

func emitJSON<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    if let data = try? encoder.encode(value),
       let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}

struct CheckResponse: Encodable {
    let available: Bool
    let status: String
}

struct TextResponse: Encodable {
    let text: String
}

struct ErrorResponse: Encodable {
    let error: String
}

@main
struct AppleFMCLI {
    static func main() async {
        let model = SystemLanguageModel.default
        let args = CommandLine.arguments

        if args.contains("--check") {
            switch model.availability {
            case .available:
                emitJSON(CheckResponse(available: true, status: "available"))
            case .unavailable(let reason):
                emitJSON(CheckResponse(available: false, status: String(describing: reason)))
            }
            return
        }

        let inputData = FileHandle.standardInput.readDataToEndOfFile()
        guard let req = try? JSONDecoder().decode(Request.self, from: inputData) else {
            emitJSON(ErrorResponse(error: "Invalid JSON request on stdin."))
            exit(1)
        }

        guard case .available = model.availability else {
            emitJSON(ErrorResponse(error: "Apple Foundation Model unavailable: \(model.availability)"))
            exit(1)
        }

        do {
            let session = LanguageModelSession(instructions: req.instructions ?? "")
            let prompt = req.prompt ?? ""
            if req.mode == "grade" {
                let schema = try GenerationSchema(
                    root: DynamicGenerationSchema(
                        name: "GradeResult",
                        description: "Relevance decision for one resume excerpt.",
                        properties: [
                            DynamicGenerationSchema.Property(
                                name: "relevant",
                                description: "True if this excerpt helps answer the question (including synonyms like iOS for iPhone/mobile). False otherwise.",
                                schema: DynamicGenerationSchema(type: Bool.self)
                            ),
                            DynamicGenerationSchema.Property(
                                name: "reason",
                                description: "Short reason under 15 words.",
                                schema: DynamicGenerationSchema(type: String.self)
                            ),
                        ]
                    ),
                    dependencies: []
                )
                let response = try await session.respond(to: prompt, schema: schema)
                let json = response.content.jsonString
                print(json)
            } else {
                let response = try await session.respond(to: prompt)
                emitJSON(TextResponse(text: response.content))
            }
        } catch {
            emitJSON(ErrorResponse(error: String(describing: error)))
            exit(1)
        }
    }
}
